from enum import Enum
from functools import lru_cache
from torchair.core import _torchair


class Status(Enum):
    SUCCESS = 0
    FUNEXEFAIL = 1
    NOTINITCANN = 2
    OPNOTEXIST = 3


def CheckSupportCann(optype, runtime_inputs={}, runtime_attrs={}):
    if runtime_inputs is None:
        runtime_inputs = {}
    if runtime_attrs is None:
        runtime_attrs = {}
    ret = CachedCheckSupportCann(
        optype, tuple(runtime_inputs.keys()), tuple(runtime_attrs.keys()))
    if ret != "support":
        AssertionError(ret)


@lru_cache(maxsize=4096)
def CachedCheckSupportCann(optype, runtime_inputs, runtime_attrs):
    ret, op_campat_ability = _torchair.get_ir_compat_ability(
        optype, runtime_inputs)
    if ret == Status.FUNEXEFAIL.value:
        return f"Call get_ir_compat_ability inner error, set env variable TNG_LOG_LEVEL=0 of more details."

    if ret == Status.NOTINITCANN.value:
        return f"Call get_ir_compat_ability find ir list size is 0, maybe you need set npu device frist."

    if ret == Status.OPNOTEXIST.value:
        return f"Call get_ir_compat_ability failed, unsupport optype {optype}, maybe you need upgrade cann version."

    for input in runtime_inputs:
        if input not in op_campat_ability["input_names"]:
            return f"unsupport input {input}, please upgrade cann version."

    for attr in runtime_attrs:
        if attr not in op_campat_ability["attr"]:
            return f"unsupport attr {attr}, please upgrade cann version."
    return "support"
