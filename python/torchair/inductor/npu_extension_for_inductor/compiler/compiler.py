from types import ModuleType
from op_code import OpCode


def aclnn(src: OpCode) -> ModuleType:
    from . import aclnn
    return aclnn.compile(src)
