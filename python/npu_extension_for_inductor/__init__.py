import functools
import os
import torch

from torch._inductor.lowering import lowerings
from torch._inductor.lowering import fallback_handler
from torch._inductor.codegen.common import register_backend_for_device
from npu_extension_for_inductor.npu import NPUScheduling, NpuWrapperCodeGen
from npu_extension_for_inductor.lowering import *

register_backend_for_device("cpu", NPUScheduling, NpuWrapperCodeGen)
register_backend_for_device("npu", NPUScheduling, NpuWrapperCodeGen)


def _wrap_npu(op, f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        if os.getenv("NPU_INDUCTOR_ALWAYS_FALLBACK", None) == "1" and isinstance(op, torch._ops.OpOverload):
            return fallback_handler(op, add_to_fallback_set=False)(*args, **kwargs)

        return f(*args, **kwargs)

    return wrapper


for op, lower_fn in lowerings.items():
    lowerings[op] = _wrap_npu(op, lower_fn)
