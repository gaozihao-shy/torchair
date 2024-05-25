import inspect
from typing import Callable, Dict

import torchair
from torch._inductor.utils import IndentedBuffer
from torchair._ge_concrete_graph.ge_graph import GeGraph, _ge_proto_dtype_to_ge_dtype, GeIRWrapper, Tensor
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.ge_ir_pb2 import GraphDef, OpDef, AttrDef
from torchair._ge_concrete_graph.ge_graph import DataType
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


class _LiveTensor:
    def __init__(self, tensor: Tensor):
        self.tensor = tensor
        self.name = f'{tensor.node.name}_{tensor.desc.name}'

    def __repr__(self):
        return self.name

    def __str__(self):
        return self.name


class _LiveOp:
    def __init__(self, target_op, py_code, outputs):
        self.target_op: OpDef = target_op
        self.name: str = target_op.name
        self.type: str = target_op.type
        self.py_code: str = py_code
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        self.outputs = []
        for output in outputs:
            if isinstance(output, list):
                self.outputs.extend([_LiveTensor(t) for t in output])
            else:
                self.outputs.append(_LiveTensor(output))
        self.op: OpDef = GeGraph.normalize_op(self.outputs[0].tensor.node)

        vals = []
        for output in outputs:
            if isinstance(output, list):
                val_names = [t.name for t in self.outputs[len(vals):len(vals) + len(output)]]
                vals.append(f"[{', '.join(val_names)}]")
            else:
                vals.append(self.outputs[len(vals)].name)
        self.vals = f"{', '.join(vals)}"

    def __getitem__(self, index):
        return self.outputs[index]

    def codegen(self, buffer: IndentedBuffer) -> None:
        buffer.splice(f"{self.vals} = {self.py_code}")
        for name, attr in self.target_op.attr.items():
            if name not in self.op.attr:
                torchair.logger.error(f"Attribute {name} not found in op {self.name}")
            elif self.op.attr[name] != attr:
                torchair.logger.error(f"Attribute {name} mismatch in op {self.name}")
                torchair.logger.error(f"Expected: {self.op.attr[name]}")
                torchair.logger.error(f"Actual: {attr}")


class CodegenGraph:
    def __init__(self, name):
        self.ge_graph = GeGraph(name=name)
        self._ops: Dict[str, _LiveOp] = {}

    def add_op(self, op: _LiveOp):
        self._ops[op.name] = op

    def get_inputs(self, op):
        inputs = []
        for input_name in op.input:
            if len(input_name):
                src, index = input_name.split(':')
                inputs.append(self._ops[src][int(index)])
            else:
                inputs.append(None)
        return inputs

    def codegen(self):
        buffer = IndentedBuffer()
        for op in self._ops.values():
            op.codegen(buffer)

        print(buffer.getvalue())

    @staticmethod
    def get_attrs(op):
        attrs = {k: get_attr_value(v)[1] for k, v in op.attr.items()}
        attrs['node_name'] = op.name
        return attrs

    def __enter__(self):
        with self.ge_graph:
            return self


class TorchairGraph:
    def __init__(self, ge_graph: GeGraph):
        self.ge_graph = ge_graph
        self._executor = TorchNpuGraph(self.ge_graph.name)

    def codegen(self):
        graph_def: GraphDef = self.ge_graph._model.graph[0]
        codegen_graph = CodegenGraph(graph_def.name)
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
                    codegen_graph.add_op(_LiveOp(op, py_code, eval(py_code)))
                    continue

                inputs = codegen_graph.get_inputs(op)
                attrs = codegen_graph.get_attrs(op)
                bound = bind_params(getattr(ge, op.type), *inputs, **attrs)

                args_str = ', '.join([repr(t) for t in bound.args])
                kwargs_str = ', '.join([f'{k}={repr(v)}' for k, v in bound.kwargs.items()])
                py_code = f"ge.{op.type}({', '.join([args_str, kwargs_str])})"

                tensor_vals = {t.name: t.tensor for t in [i for i in inputs if i is not None]}
                codegen_graph.add_op(_LiveOp(op, py_code, eval(py_code, globals(), tensor_vals)))

        codegen_graph.codegen()


TorchairGraph(graph).codegen()