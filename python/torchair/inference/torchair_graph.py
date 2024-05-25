import enum
import inspect
from typing import Dict, Callable

import torch
import torchair
from torch._inductor.utils import IndentedBuffer
from torchair.ge_concrete_graph.ge_graph import (
    GeGraph,
    _ge_proto_dtype_to_ge_dtype,
    GeIRWrapper,
    Tensor,
)
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.ge_ir_pb2 import GraphDef, OpDef, AttrDef
from torchair.ge_concrete_graph.ge_graph import DataType


def as_typed_attr(attr):
    typed_attr = ge.attr.Int.get(attr) or ge.attr.Float.get(attr) or ge.attr.Str.get(
        attr) or ge.attr.Bool.get(attr) or ge.attr.DataType.get(attr) or ge.attr.ListInt.get(
        attr) or ge.attr.ListFloat.get(attr) or ge.attr.ListStr.get(
        attr) or ge.attr.ListBool.get(attr) or ge.attr.ListDataType.get(
        attr) or ge.attr.ListListInt.get(attr) or ge.attr.ListListFloat.get(attr)
    if typed_attr is None:
        raise ValueError(f"Can't handle attribute {attr}")
    return typed_attr


def get_attr_value(attr: AttrDef):
    return as_typed_attr(attr).value


def bind_params(func: GeIRWrapper, *args, **kwargs):
    named_kwargs = {}
    for k, v in kwargs.items():
        if k in func.signature.parameters:
            named_kwargs[k] = v
        elif f"{k}_changed_as_is_python_key" in func.signature.parameters:
            named_kwargs[f"{k}_changed_as_is_python_key"] = v
        elif f"{k}_changed_as_duplicate_with_input" in func.signature.parameters:
            named_kwargs[f"{k}_changed_as_duplicate_with_input"] = v

    bound = func.signature.bind(*args, **named_kwargs)
    return bound


class _CodegenTensor:
    def __init__(self, tensor: Tensor):
        self.tensor = tensor
        self.desc = tensor.desc
        self.name = f"{tensor.node.name}_{tensor.desc.name}"

    def __repr__(self):
        return self.name

    def __str__(self):
        return self.name


class _UnfedOptionalTensor:
    def __init__(self):
        self.name = "None"

    def __repr__(self):
        return self.name

    def __str__(self):
        return self.name


class _CodegenOp:
    def __init__(self, target_op: OpDef, py_code, outputs, *, comments=None):
        self.target_op = target_op
        self.name: str = target_op.name
        self.type: str = target_op.type
        self.py_code: str = py_code
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        self.outputs = []
        for output in outputs:
            if isinstance(output, list):
                self.outputs.extend([_CodegenTensor(t) for t in output])
            else:
                self.outputs.append(_CodegenTensor(output))
        self.op: OpDef = self.outputs[0].tensor.node
        if comments is not None:
            self.comments = '\n'.join([f'# {v}' for v in comments.split("\n")])
        else:
            self.comments = None

        self.vals = []
        for output in outputs:
            if isinstance(output, list):
                val_names = [
                    t.name
                    for t in self.outputs[len(self.vals): len(self.vals) + len(output)]
                ]
                self.vals.append(f"[{', '.join(val_names)}]")
            else:
                self.vals.append(self.outputs[len(self.vals)].name)

    def __getitem__(self, index):
        return self.outputs[index]

    def codegen(self, buffer: IndentedBuffer) -> None:
        if self.comments is not None:
            buffer.splice(f"{self.comments}")
        buffer.splice(f"{', '.join(self.vals)} = {self.py_code}")
        for name, attr in self.target_op.attr.items():
            if name not in self.op.attr:
                if name == "_force_unknown_shape":
                    buffer.writeline(
                        f"{self.op.name}.set_attr_force_unknown_shape(True)"
                    )
                elif name == "input_layout_info":
                    buffer.writeline(
                        f"{self.op.name}.set_input_layout_info({get_attr_value(attr)})"
                    )
                elif name == "output_layout_info":
                    buffer.writeline(
                        f"{self.op.name}.set_output_layout_info({get_attr_value(attr)})"
                    )
                else:
                    torchair.logger.error(
                        f"Attribute '{name}' {as_typed_attr(attr)} not recover to {self.name}"
                    )
            elif not name.startswith('_') and self.op.attr[name] != attr:
                torchair.logger.error(
                    f"Attribute {name} mismatch in op {self.name}, "
                    f"expected: {as_typed_attr(self.op.attr[name])}, actual: {as_typed_attr(attr)}"
                )


class _CustomOp:
    def __init__(self, target_op: OpDef, inputs):
        self.name = target_op.name
        self.type = target_op.type
        self.target_op = target_op
        self.inputs = inputs
        self.outputs = [
            _CodegenTensor(Tensor(self.target_op, i))
            for i in range(len(target_op.output_desc))
        ]
        self.vals = [t.name for t in self.outputs]

    def __getitem__(self, index):
        return self.outputs[index]

    def codegen(self, buffer: IndentedBuffer) -> None:
        ir_names = [desc.name for desc in self.target_op.input_desc]
        input_maps = {k: v for k, v in zip(ir_names, [t.name for t in self.inputs])}
        input_str = ", ".join([f"{repr(k)}: {v}" for k, v in input_maps.items()])
        attr_maps = {k: as_typed_attr(v) for k, v in self.target_op.attr.items()}
        output_names = [output.desc.name for output in self.outputs]

        buffer.splice(
            f"{', '.join(self.vals)} = ge.custom_op({repr(self.type)}, inputs={{{input_str}}}, "
            f"attrs={repr(attr_maps)}, outputs={repr(output_names)}, node_name='{self.name}')"
        )


class _CodegenGraph:
    def __init__(self, graph_def: GraphDef):
        self._graph_def = graph_def
        self._ops: Dict[str, _CodegenOp] = {}

    def add_op(self, op: OpDef):
        if op.type == "Data":
            self.add_data(op)
            return
        if op.type == "Const":
            self.add_const(op)
            return

        builder = getattr(ge, op.type, None)
        if builder is None:
            self._ops[op.name] = _CustomOp(op, self.get_inputs(op))
            return

        try:
            inputs = self.get_inputs(op)
            attrs = self.get_attrs(op)
            bound = bind_params(builder, *inputs, **attrs)
        except TypeError as e:
            self._ops[op.name] = _CustomOp(op, inputs)
            return

        args_str = ", ".join([repr(t) for t in bound.args])
        kwargs_str = ", ".join(
            [f"{k}={repr(v)}" for k, v in bound.kwargs.items()]
        )
        py_code = f"ge.{op.type}({', '.join([args_str, kwargs_str])})"

        tensor_vals = {
            t.name: t.tensor
            for t in [
                i for i in inputs if not isinstance(i, _UnfedOptionalTensor)
            ]
        }
        self._ops[op.name] = _CodegenOp(op, py_code, eval(py_code, globals(), tensor_vals))

    def add_data(self, op: OpDef):
        kwargs = {}
        kwargs["index"] = op.attr["index"].i
        kwargs["dtype"] = _ge_proto_dtype_to_ge_dtype(
            op.output_desc[0].dtype
        )
        kwargs["shape"] = list(op.output_desc[0].shape.dim)
        kwargs["format"] = op.output_desc[0].layout
        kwargs["placement"] = op.output_desc[0].device_type
        kwargs["node_name"] = op.name
        py_code = f"ge.Data({', '.join([f'{k}={repr(v)}' for k, v in kwargs.items()])})"
        self._ops[op.name] = _CodegenOp(op, py_code, eval(py_code))

    def add_const(self, op: OpDef):
        tensor = op.attr["value"].t
        dtype = _ge_proto_dtype_to_ge_dtype(tensor.desc.dtype)
        shape = list(tensor.desc.shape.dim)
        py_code = f"ge.RawConst({tensor.data}, dtype={dtype}, shape={shape}, node_name='{op.name}')"
        comments = op.attr["_readable_value"].s.decode() if "_readable_value" in op.attr else None
        self._ops[op.name] = _CodegenOp(op, py_code, eval(py_code), comments=comments)

    def get_inputs(self, op):
        inputs = []
        for input_name in op.input:
            if len(input_name):
                src, index = input_name.split(":")
                inputs.append(self._ops[src][int(index)])
            else:
                inputs.append(_UnfedOptionalTensor())
        return inputs

    def codegen(self):
        self._ops.clear()
        with GeGraph(name=self._graph_def.name):
            for op in self._graph_def.op:
                self.add_op(op)

        buffer = IndentedBuffer()
        buffer.splice(f"with GeGraph(name='{self._graph_def.name}') as graph:")
        with buffer.indent():
            for op in self._ops.values():
                op.codegen(buffer)

        print(buffer.getvalue())

    @staticmethod
    def get_attrs(op):
        attrs = {k: get_attr_value(v) for k, v in op.attr.items()}
        attrs["node_name"] = op.name
        return attrs


class CustomOpDefine:
    class InputType(enum.Enum):
        Required = 0
        Optional = 1
        Dynamic = 2

    class OutputType(enum.Enum):
        Required = 0
        Dynamic = 2

    def __init__(self, op_type: str):
        self._op_type = op_type
        self._inputs = dict()
        self._outputs = dict()
        self._infer_output_nums = None
        self._attrs = dict()

    def input(self, name):
        self._inputs[name] = self.InputType.Required
        return self

    def input_optional(self, name):
        self._inputs[name] = self.InputType.Optional
        return self

    def input_dynamic(self, name):
        self._inputs[name] = self.InputType.Dynamic
        return self

    def output(self, name: str):
        self._outputs[name] = self.OutputType.Required
        return self

    def output_dynamic(self, name: str):
        self._outputs[name] = self.OutputType.Dynamic
        return self

    def infer_output_nums(self, func: Callable):
        self._infer_output_nums = func
        return self

    def attr(self, name: str, value):
        self._attrs[name] = value
        return self

    def __call__(self, *, inputs, attrs):
        for k, v in inputs.items():
            if k not in self._inputs:
                raise ValueError(f"Unknown input {k} for op {self._op_type}")
        for k, v in self._inputs.items():
            tensor = inputs.get(k, None)
            if v == self.InputType.Required:
                if not isinstance(tensor, Tensor):
                    raise ValueError(f"Required input {k} type error {tensor}")
            elif v == self.InputType.Optional:
                if not isinstance(tensor, Tensor) and tensor is not None:
                    raise ValueError(f"Optional input {k} type error {tensor}")
            elif v == self.InputType.Dynamic:
                if not isinstance(tensor, (list, tuple)) or not all([isinstance(v, Tensor) for v in tensor]):
                    raise ValueError(f"Dynamic input {k} type error {tensor}")

        for k, v in attrs.items():
            if k not in self._attrs:
                raise ValueError(f"Unknown attr {k} for op {self._op_type}")
        for k, builder in self._attrs.items():
            if attrs.get(k, None) is None and builder.value is None:
                raise ValueError(f"Required attr {k} not found")
            attrs[k] = builder(attrs.get(k, None))

        outputs = []
        output_nums = self._infer_output_nums(inputs, attrs) if self._infer_output_nums is not None else {}
        for k, v in self._outputs.items():
            if v == self.OutputType.Dynamic:
                output_num = output_nums.get(k, -1)
                if output_num < 0:
                    raise ValueError(
                        f"Dynamic output {k} num {output_num} invalid, implement 'infer_output_nums' for it first.")
                outputs.append((k, output_num))
            else:
                outputs.append(k)
        return ge.custom_op(self._op_type, inputs=inputs, attrs=attrs, outputs=outputs)


def _infer_output_nums(inputs, attrs):
    return {'z': 3}


zj_op = (CustomOpDefine("ZJOp")
         .input("x1")
         .input("x2")
         .output("y")
         .output_dynamic("z")
         .attr("attr1", ge.attr.ListInt([1, 2, 3]))
         .attr("attr2", ge.attr.ListFloat)
         .attr("attr3", ge.attr.ListListInt)
         .attr("attr4", ge.attr.Float)
         .infer_output_nums(_infer_output_nums))

with GeGraph() as graph:
    x1 = ge.Const(torch.ones(3, 4, dtype=torch.float32))
    x2 = ge.Data(index=0, shape=[3, 4], dtype=DataType.DT_FLOAT, placement="NPU")
    p = ge.PlaceHolder(x1, parentOpType="haha")
    mul = ge.MatMul(x1, x2, None, transpose_x1=True)
    res = zj_op(inputs={'x1': x1, 'x2': x2}, attrs={'attr2': [1, 2, 3], 'attr3': [[1, 2], [3, 4]], 'attr4': 3})

    _CodegenGraph(graph).codegen()
