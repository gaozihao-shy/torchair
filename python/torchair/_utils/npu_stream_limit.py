import torch
import torch_npu
from torch.fx.node import has_side_effect


lib = torch.library.Library("npu_define", "FRAGMENT")  # noqa: TOR901


lib.define("set_device_limit(int device, int cube_num, int vector_num) -> None")
has_side_effect(torch.ops.npu_define.set_device_limit)
ori_npu_set_device_limit = torch.npu.set_device_limit

@torch.library.impl(lib, "set_device_limit", "Meta")
def _set_device_limit_meta(device, cube_num=-1, vector_num=-1):
    return None

@torch.library.impl(lib, "set_device_limit", "PrivateUse1")
def _set_device_limit_impl(device, cube_num=-1, vector_num=-1):
    if cube_num == vector_num == -1:
        return
    ori_npu_set_device_limit(device.item(), cube_num, vector_num)

def _patch_npu_set_device_limit(device, cube_num=-1, vector_num=-1):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_set_device_limit(device, cube_num, vector_num)
    return torch.ops.npu_define.set_device_limit(device, cube_num, vector_num)


lib.define("set_stream_limit(int stream_id, int device_index, int device_type, int cube_num, int vector_num) -> None")
has_side_effect(torch.ops.npu_define.set_stream_limit)
ori_npu_set_stream_limit = torch.npu.set_stream_limit

@torch.library.impl(lib, "set_stream_limit", "Meta")
def _set_stream_limit_meta(stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    return None

@torch.library.impl(lib, "set_stream_limit", "PrivateUse1")
def _set_stream_limit_impl(stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    if cube_num == vector_num == -1:
        return    
    stream = torch_npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_set_stream_limit(stream, cube_num, vector_num)

def _patch_npu_set_stream_limit(stream, cube_num=-1, vector_num=-1):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_set_stream_limit(stream, cube_num, vector_num)
    return torch.ops.npu_define.set_stream_limit(stream.stream_id, stream.device_index, 
                                                 stream.device_type, cube_num, vector_num)


lib.define("reset_stream_limit(int stream_id, int device_index, int device_type) -> None")
has_side_effect(torch.ops.npu_define.reset_stream_limit)
ori_npu_reset_stream_limit = torch.npu.reset_stream_limit

@torch.library.impl(lib, "reset_stream_limit", "Meta")
def _reset_stream_limit_meta(stream_id, device_index, device_type):
    return None

@torch.library.impl(lib, "reset_stream_limit", "PrivateUse1")
def _reset_stream_limit_impl(stream_id, device_index, device_type):
    stream = torch_npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_reset_stream_limit(stream)

def _patch_npu_reset_stream_limit(stream):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_reset_stream_limit(stream)
    return torch.ops.npu_define.reset_stream_limit(stream.stream_id, stream.device_index, stream.device_type)