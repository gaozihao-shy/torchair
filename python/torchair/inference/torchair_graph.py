import inspect
from typing import Callable, Dict

import torchair
from torch._inductor.utils import IndentedBuffer
from torchair.ge_concrete_graph.ge_graph import GeGraph, _ge_proto_dtype_to_ge_dtype, GeIRWrapper, Tensor
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.ge_ir_pb2 import GraphDef, OpDef, AttrDef
from torchair.ge_concrete_graph.ge_graph import DataType
from torchair.core._backend import TorchNpuGraph


class AttrFormater:
    def __init__(self, attr):
        self.attr = attr

    def __repr__(self):
        return self.attr

    def __str__(self):
        return self.attr


def get_attr_value(attr):
    if attr.HasField('s'):
        return "string", attr.s.decode()
    elif attr.HasField('i'):
        return "int", attr.i
    elif attr.HasField('f'):
        return "float", attr.f
    elif attr.HasField('b'):
        return "bool", attr.b
    elif attr.HasField('bt'):
        return "bytes", attr.bt
    elif attr.HasField('list'):
        if attr.list.val_type == AttrDef.ListValue.VT_LIST_STRING:
            return "list(string)", [s.decode() for s in attr.list.s]
        elif attr.list.val_type == AttrDef.ListValue.VT_LIST_INT:
            return "list(int)", attr.list.i
        elif attr.list.val_type == AttrDef.ListValue.VT_LIST_FLOAT:
            return "list(float)", attr.list.f
        # Add more cases for other list types if needed
    elif attr.HasField('func'):
        return "NamedAttrs", attr.func
    elif attr.HasField('td'):
        return "TensorDescriptor", attr.td
    elif attr.HasField('t'):
        return "TensorDef", attr.t
    elif attr.HasField('g'):
        return "GraphDef", attr.g
    elif attr.HasField('list_list_int'):
        return "list(list(int))", [[x for x in list_int.list_i] for list_int in attr.list_list_int]
    elif attr.HasField('dt'):
        return "ge::DataType", attr.dt
    elif attr.HasField('list_list_float'):
        return "list(list(float))", [[x for x in list_float.list_f] for list_float in attr.list_list_float]

    return None, None


def bind_params(func: GeIRWrapper, *args, **kwargs):
    named_kwargs = {k: v for k, v in kwargs.items() if k in func.signature.parameters}
    bound = func.signature.bind(*args, **named_kwargs)
    return bound


graph = GeGraph()
with graph:
    x1 = ge.Data(index=0, shape=[3, 4],
                 dtype=DataType.DT_FLOAT, placement='NPU')
    x2 = ge.Data(index=1, shape=[3, 4],
                 dtype=DataType.DT_FLOAT, placement='NPU')
    p = ge.PlaceHolder(x1, parentOpType="haha")
    res = ge.MatMul(x1, x2, None, transpose_x1=True)
    res._node.attr['unused'].list.val_type = 2
    res._node.attr['unused'].list.i.extend([1, 2, 3])


class _CodegenTensor:
    def __init__(self, tensor: Tensor):
        self.tensor = tensor
        self.name = f'{tensor.node.name}_{tensor.desc.name}'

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
    def __init__(self, target_op: OpDef, py_code, outputs):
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

        self.vals = []
        for output in outputs:
            if isinstance(output, list):
                val_names = [t.name for t in self.outputs[len(vals):len(vals) + len(output)]]
                self.vals.append(f"[{', '.join(val_names)}]")
            else:
                self.vals.append(self.outputs[len(self.vals)].name)

    def __getitem__(self, index):
        return self.outputs[index]

    def codegen(self, buffer: IndentedBuffer) -> None:
        buffer.splice(f"{', '.join(self.vals)} = {self.py_code}")
        for name, attr in self.target_op.attr.items():
            if name not in self.op.attr:
                if name == '_force_unknown_shape':
                    buffer.writeline(f"{self.op.name}.set_attr_force_unknown_shape(True)")
                elif name == 'input_layout_info':
                    buffer.writeline(f"{self.op.name}.set_input_layout_info({get_attr_value(attr)[1]})")
                elif name == 'output_layout_info':
                    buffer.writeline(f"{self.op.name}.set_output_layout_info({get_attr_value(attr)[1]})")
                else:
                    torchair.logger.error(f"Attribute '{name}' {get_attr_value(attr)} not recover to {self.name}")
            elif self.op.attr[name] != attr:
                torchair.logger.error(f"Attribute {name} mismatch in op {self.name}, "
                                      f"expected: {get_attr_value(self.op.attr[name])}, actual: {get_attr_value(attr)}")


class _CustomOp:
    def __init__(self, target_op: OpDef, inputs):
        self.name = target_op.name
        self.type = target_op.type
        self.target_op = target_op
        self.inputs = inputs
        self.outputs = [_CodegenTensor(Tensor(self.target_op, i)) for i in range(len(target_op.output_desc))]
        self.vals = [t.name for t in self.outputs]

    def __getitem__(self, index):
        return self.outputs[index]

    def codegen(self, buffer: IndentedBuffer) -> None:
        self.target_op.name = b''
        self.target_op.type = b''
        self.target_op.input[:] = []
        input_str = ', '.join([f"{t.name}" for t in self.inputs])
        buffer.splice(f"{', '.join(self.vals)} = ge.UserCustom.{self.type}({input_str}, node_name='{self.name}', "
                      f"attrs={repr(str(self.target_op))})")


class _CodegenGraph:
    def __init__(self, name):
        self.ge_graph = GeGraph(name=name)
        self._ops: Dict[str, _CodegenOp] = {}

    def add_op(self, op: _CodegenOp):
        self._ops[op.name] = op

    def get_inputs(self, op):
        inputs = []
        for input_name in op.input:
            if len(input_name):
                src, index = input_name.split(':')
                inputs.append(self._ops[src][int(index)])
            else:
                inputs.append(_UnfedOptionalTensor())
        return inputs

    def codegen(self):
        buffer = IndentedBuffer()
        buffer.splice(f"with GeGraph(name='{self.ge_graph.name}') as graph:")
        with buffer.indent():
            for op in self._ops.values():
                op.codegen(buffer)

        print(buffer.getvalue())

    @staticmethod
    def get_attrs(op):
        attrs = {k: get_attr_value(v)[1] for k, v in op.attr.items()}
        attrs['node_name'] = op.name
        return attrs


class TorchairGraph:
    def __init__(self, ge_graph: GeGraph):
        self.ge_graph = ge_graph
        self._executor = TorchNpuGraph(self.ge_graph.name)

    def codegen(self):
        graph_def: GraphDef = self.ge_graph._model.graph[0]
        codegen_graph = _CodegenGraph(graph_def.name)
        with codegen_graph.ge_graph:
            for op in graph_def.op:
                if op.type == "Data":
                    kwargs = {}
                    kwargs['index'] = op.attr["index"].i
                    kwargs['dtype'] = _ge_proto_dtype_to_ge_dtype(op.output_desc[0].dtype)
                    kwargs['shape'] = list(op.output_desc[0].shape.dim)
                    kwargs['format'] = op.output_desc[0].layout
                    kwargs['placement'] = op.output_desc[0].device_type
                    kwargs['node_name'] = op.name
                    py_code = f"ge.Data({', '.join([f'{k}={repr(v)}' for k, v in kwargs.items()])})"
                    codegen_graph.add_op(_CodegenOp(op, py_code, eval(py_code)))
                    continue

                builder = getattr(ge, op.type, None)
                if builder is None or op.type == "MatMul":
                    codegen_graph.add_op(_CustomOp(op, codegen_graph.get_inputs(op)))
                    continue

                inputs = codegen_graph.get_inputs(op)
                attrs = codegen_graph.get_attrs(op)
                bound = bind_params(builder, *inputs, **attrs)

                args_str = ', '.join([repr(t) for t in bound.args])
                kwargs_str = ', '.join([f'{k}={repr(v)}' for k, v in bound.kwargs.items()])
                py_code = f"ge.{op.type}({', '.join([args_str, kwargs_str])})"

                tensor_vals = {t.name: t.tensor for t in [i for i in inputs if not isinstance(i, _UnfedOptionalTensor)]}
                codegen_graph.add_op(_CodegenOp(op, py_code, eval(py_code, globals(), tensor_vals)))

        codegen_graph.codegen()


TorchairGraph(graph).codegen()
