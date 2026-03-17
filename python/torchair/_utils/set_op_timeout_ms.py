import torch
import torch_npu
import torchair
from torch.fx.node import has_side_effect

lib = torch.library.Library("npu_define", "FRAGMENT")  # noqa: TOR901

lib.define("set_op_timeout_ms(int timeout) -> None")
has_side_effect(torch_npu.npu_define.set_op_timeout_ms.default)
ori_npu_set_op_timeout_ms = torch_npu.npu.set_op_timeout_ms

@torch.library.impl(lib, "set_op_timeout_ms", "Meta")
def _set_op_timeout_ms_meta(timeout):
    return None

@torch.library.impl(lib, "set_op_timeout_ms", "CompositeExplicitAutograd")
def _set_op_timeout_ms_impl(timeout):
    ori_npu_set_op_timeout_ms(timeout)

def _patch_set_op_timeout_ms(timeout):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_set_op_timeout_ms(timeout)
    return torch_npu.npu.set_op_timeout_ms(timeout)

