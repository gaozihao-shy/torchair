# import torchair
# from torchair.ge_concrete_graph.utils import dtype_promote
# from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
# from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec
# from torchair.ge_concrete_graph.ge_graph import get_default_ge_graph, next_unique_name
# from torchair.ge_concrete_graph.ge_graph import compat_as_bytes, compat_as_bytes_list


string_ir  = """
REG_OP(Add)
    .INPUT(x1, "type")
    .INPUT(x2, "type")
    .OUTPUT(y, "type")
    .OP_END_FACTORY_REG(Add)
"""


def parse_ge_ir(string_ir):
    parsed_code = ""
    lines = string_ir.strip().split('\n')
    for line in lines:
        if line.lstrip().startswith('REG_OP('):
            op_name = line.split('(')[1].split(')')[0]
            print(f"op_name {op_name}")
            parsed_code += f"REG_OP('{op_name}')"
        elif line.lstrip().startswith('.INPUT('):
            name, dtype_str = line.split('(')[1].split(', ')[:2]
            print(f"input_name {name}")
            parsed_code += line.lstrip().replace(f".INPUT({name}", f".INPUT('{name}'")
        elif line.lstrip().startswith('.OUTPUT('):
            name, dtype_str = line.split('(')[1].split(', ')[:2]
            print(f"output_name {name}")
            parsed_code += line.lstrip().replace(f".OUTPUT({name}", f".OUTPUT('{name}'")
        elif line.lstrip().startswith('.OP_END_FACTORY_REG('):
            name = line.split('(')[1].strip(')')
            print(f"end reg name {name}")
            parsed_code += line.lstrip().replace(name, f"'{name}'")
        else:
            parsed_code += line.lstrip()
    print(parsed_code)
    return parsed_code

class FunctionRegistry:
    def __init__(self):
        self.functions = {}

    def register_function(self, name, func):
        self.functions[name] = func

    def __getattr__(self, name):
        if name in self.functions:
            return self.functions[name]
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


custom = FunctionRegistry()

class REG_OP():
    def __init__(self, op_name):
        self.op_name = op_name
        self.inputs = {}
        self.attrs = {}
        self.outputs = {}

    def INPUT(self, arg_name, type=None):
        self.inputs[arg_name] = None
        return self

    def OUTPUT(self, arg_name, type=None):
        self.outputs[arg_name] = None
        return self

    def OP_END_FACTORY_REG(self, op_name):
        assert self.op_name == op_name
        py_code = """def fun(inputs={}, attrs={}, outputs={}):
    print("exec codegen func")
        """
        from types import ModuleType
        custom_op = ModuleType('custom_op')
        exec(compile(py_code, '<string>', 'exec'), custom_op.__dict__, custom_op.__dict__)
        custom.register_function(op_name, getattr(custom_op, 'fun'))


parsed_code = parse_ge_ir(string_ir)
exec(compile(parsed_code, '<string>', 'exec'))


@register_fx_node_ge_converter(torch.ops.npu_define.custom_op.default)
def conveter_custom_op(
        input1: Tensor,
        input2: Tensor,
        out: Tensor = None,
        meta_outputs: Any = None):
    input1, input2 = dtype_promote(input1, input2, target_dtype=meta_outputs.dtype)
    return custom.Add(
                inputs={"x1": input1, "x2": input2},
            )