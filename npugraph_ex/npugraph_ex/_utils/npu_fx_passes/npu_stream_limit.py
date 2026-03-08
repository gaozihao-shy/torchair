import torch
import torch_npu
from torch.fx.node import has_side_effect

lib = torch.library.Library("npu_define", "FRAGMENT")
lib.define(
    "set_stream_limit(str user_stream_label, int stream_id, int device_index, int device_type, int cube_num, int vector_num) -> None")
has_side_effect(torch.ops.npu_define.set_stream_limit.default)
ori_npu_set_stream_limit = torch.npu.set_stream_limit

@torch.library.impl(lib, "set_stream_limit", "Meta")
def _set_stream_limit_meta(user_stream_label, stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    return None

@torch.library.impl(lib, "set_stream_limit", "CompositeExplicitAutograd")
def _set_stream_limit_impl(user_stream_label, stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    if cube_num == vector_num == -1:
        return
    stream = torch_npu.npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_set_stream_limit(stream, cube_num, vector_num)

def _patch_npu_set_stream_limit(stream, cube_num=-1, vector_num=-1):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_set_stream_limit(stream, cube_num, vector_num)
    return torch.ops.npu_define.set_stream_limit("current_stream", stream.stream_id, stream.device_index,
                                                 stream.device_type, cube_num, vector_num)


lib.define("reset_stream_limit(str user_stream_label, int stream_id, int device_index, int device_type) -> None")
has_side_effect(torch.ops.npu_define.reset_stream_limit.default)
ori_npu_reset_stream_limit = torch.npu.reset_stream_limit

@torch.library.impl(lib, "reset_stream_limit", "Meta")
def _reset_stream_limit_meta(user_stream_label, stream_id, device_index, device_type):
    return None

@torch.library.impl(lib, "reset_stream_limit", "CompositeExplicitAutograd")
def _reset_stream_limit_impl(user_stream_label, stream_id, device_index, device_type):
    stream = torch_npu.npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_reset_stream_limit(stream)


def _patch_npu_reset_stream_limit(stream):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_reset_stream_limit(stream)
    return torch.ops.npu_define.reset_stream_limit(stream.stream_id, stream.device_index, stream.device_type)


lib.define("current_stream(int? device=None) -> None")
has_side_effect(torch.ops.npu_define.current_stream.default)
ori_npu_current_stream = torch.npu.current_stream

@torch.library.impl(lib, "current_stream", "Meta")
def _current_stream_meta(device=None):
    return None

@torch.library.impl(lib, "current_stream", "CompositeExplicitAutograd")
def _current_stream_impl(device=None):
    ori_npu_current_stream(device)

def _patch_npu_current_stream(device=None):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_current_stream(device)
    return torch.ops.npu_define.current_stream(device)