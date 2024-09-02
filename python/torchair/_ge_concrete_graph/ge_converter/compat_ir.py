from enum import Enum
from typing import Dict, Union, List, Optional, Tuple
from functools import lru_cache

from torchair.core import _torchair
from torchair.ge.ge_custom import custom_op
from torchair.ge._ge_graph import Tensor
from torchair.ge.attr import _Attr


class IrDef():
    def __init__(self, op_type: str):
        self.op_type = op_type
        self.required_inputs = {}
        self.optional_inputs = {}
        self.dynamic_inputs = {}
        self.required_attrs = {}
        self.optional_attrs = {}
        self.outputs = {}
        self.dynamic_outputs = {}

    def input(self, input_name: str, support_dtype: str):
        self.required_inputs[input_name] = support_dtype
        return self

    def optional_input(self, input_name: str, support_dtype: str):
        self.optional_inputs[input_name] = support_dtype
        return self

    def dynamic_input(self, input_name: str, support_dtype: str):
        self.dynamic_inputs[input_name] = support_dtype
        return self

    def attr(self, attr_name: str, default_value: _Attr):
        self.optional_attrs[attr_name] = default_value
        return self

    def required_attr(self, attr_name: str, attr_dtype):
        self.required_attrs[attr_name] = attr_dtype
        return self

    def output(self, output_name, support_dtype: str):
        self.outputs[output_name] = support_dtype
        return self

    def dynamic_output(self, output_name, support_dtype: str):
        self.dynamic_outputs[output_name] = support_dtype
        return self


def ge_op(op_type: str, *, inputs: Optional[Dict[str, Optional[Union['Tensor', List['Tensor']]]]],
          outputs: Optional[List[Union[str, Tuple[str, int]]]], attrs: Optional[Dict[str, '_Attr']] = None,
          node_name: Optional[str] = None, ir: IrDef):
    required_optional_input = []
    if inputs is not None:
        if not isinstance(inputs, dict):
            raise AssertionError(
                f"Invalid input type:{type(inputs).__name__} vs expect one of [None, dict] for ge_op op '{op_type}'.")

        inputs = {k: v for k, v in inputs.items() if v is not None}
        for runtime_input_name in inputs.keys():
            if runtime_input_name in ir.optional_inputs:
                required_optional_input.append(runtime_input_name)

    required_optional_attr = []
    if attrs is not None:
        if not isinstance(attrs, dict):
            raise AssertionError(
                f"Invalid attrs type:{type(attrs).__name__} vs expect one of [None, dict] for ge_op op '{op_type}'.")
        attrs = {
            k: v for k, v in attrs.items()
            if k not in ir.optional_attrs or v != ir.optional_attrs[k]
        }
        required_optional_attr.extend([
            k for k, v in attrs.items() if k in ir.optional_attrs and v != ir.optional_attrs[k]
        ])

    is_cann_compat(op_type, runtime_optional_inputs=required_optional_input,
                   runtime_optional_attrs=required_optional_attr, ir_optional_inputs=ir.optional_inputs)
    return custom_op(op_type=op_type, inputs=inputs, outputs=outputs, attrs=attrs, node_name=node_name)


def is_cann_compat(optype, runtime_optional_inputs, runtime_optional_attrs, ir_optional_inputs):
    error_msg, op_campat_ability = get_cann_support_attr_and_optional_input(
        optype, tuple(ir_optional_inputs.keys()))
    if error_msg != "":
        raise AssertionError(error_msg)

    unsupport_optional_input = []
    unsupport_optional_attr = []
    for input_name in runtime_optional_inputs:
        if input_name not in op_campat_ability["optional_inputs"]:
            unsupport_optional_input.append(input_name)
    for attr in runtime_optional_attrs:
        if attr not in op_campat_ability["attr"]:
            unsupport_optional_attr.append(attr)

    if len(unsupport_optional_input) != 0 or len(unsupport_optional_attr) != 0:
        raise AssertionError(
            f"optype {optype} unsupport optional input {unsupport_optional_input}, "
            f"optional attr {unsupport_optional_attr} , please upgrade cann version.")


@lru_cache(maxsize=4096)
def get_cann_support_attr_and_optional_input(optype, ir_optional_inputs):
    return _torchair.get_ir_compat_ability(optype, ir_optional_inputs)
