from torchair.core import _torchair

geir_ability = {}


def GetOptional(optional_inputs, optional_attrs):
    runtime_optional_inputs = []
    runtime_optional_attrs = []
    for optional_input in optional_inputs:
        runtime_optional_input, input_name = optional_input
        if runtime_optional_input is not None:
            runtime_optional_inputs.append(input_name)
    for optional_attr in optional_attrs:
        runtime_optional_attr, attr_name, attr_default_value = optional_attr
        if runtime_optional_attr != attr_default_value:
            runtime_optional_attrs.append(attr_name)
    return runtime_optional_inputs, runtime_optional_attrs


def CheckSupportCann(optype, optional_inputs, optional_attrs):
    if optype not in geir_ability:
        ret, op_campat_ability = _torchair.get_ir_compat_ability(
            optype, optional_inputs)
        if ret != 0:
            AssertionError(
                "Get op campat ability failed, " + 
                "a possible solution to try is to call torch.npu.set_device for operator registration.")
        geir_ability[optype] = op_campat_ability

    runtime_optional_inputs, runtime_optional_attr = GetOptional(
        optional_inputs, optional_attrs)

    for optional_input in runtime_optional_inputs:
        if optional_input not in geir_ability[optype]["optional_input_names"]:
            AssertionError(
                "unsupport optional input, please update cann version.")

    for optional_attr in runtime_optional_attr:
        if optional_attr not in geir_ability[optype]["attr"]:
            AssertionError(
                "unsupport optional input, please update cann version.")
