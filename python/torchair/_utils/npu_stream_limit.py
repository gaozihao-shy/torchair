import torch
import torch_npu
from torch.fx.node import has_side_effect


lib = torch.library.Library("npu_define", "FRAGMENT")  # noqa: TOR901


lib.define("set_device_limit(int device, int cube_num, int vector_num) -> None")
has_side_effect(torch.ops.npu_define.set_device_limit.default)
ori_npu_set_device_limit = torch.npu.set_device_limit

@torch.library.impl(lib, "set_device_limit", "Meta")
def _set_device_limit_meta(device, cube_num=-1, vector_num=-1):
    return None

@torch.library.impl(lib, "set_device_limit", "CompositeExplicitAutograd")
def _set_device_limit_impl(device, cube_num=-1, vector_num=-1):
    if cube_num == vector_num == -1:
        return
    ori_npu_set_device_limit(device, cube_num, vector_num)

def _patch_npu_set_device_limit(device, cube_num=-1, vector_num=-1):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_set_device_limit(device, cube_num, vector_num)
    return torch.ops.npu_define.set_device_limit(device, cube_num, vector_num)


lib.define("get_device_limit(int device) -> (Scalar, Scalar)")
has_side_effect(torch.ops.npu_define.get_device_limit.default)
ori_npu_get_device_limit = torch.npu.get_device_limit

@torch.library.impl(lib, "get_device_limit", "Meta")
def _get_device_limit_meta(device):
    return 0, 0

@torch.library.impl(lib, "get_device_limit", "CompositeExplicitAutograd")
def _get_device_limit_impl(device):
    _dict = ori_npu_get_device_limit(device)
    return _dict['cube_core_num'], _dict['vector_core_num']

def _patch_npu_get_device_limit(device):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_get_device_limit(device)
    
    cube, vector = torch.ops.npu_define.get_device_limit(device)
    return {'cube_core_num': cube, 'vector_core_num': vector}


lib.define("set_stream_limit(int stream_id, int device_index, int device_type, int cube_num, int vector_num) -> None")
has_side_effect(torch.ops.npu_define.set_stream_limit.default)
ori_npu_set_stream_limit = torch.npu.set_stream_limit

@torch.library.impl(lib, "set_stream_limit", "Meta")
def _set_stream_limit_meta(stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    return None

@torch.library.impl(lib, "set_stream_limit", "CompositeExplicitAutograd")
def _set_stream_limit_impl(stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    if cube_num == vector_num == -1:
        return    
    stream = torch_npu.npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_set_stream_limit(stream, cube_num, vector_num)

def _patch_npu_set_stream_limit(stream, cube_num=-1, vector_num=-1):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_set_stream_limit(stream, cube_num, vector_num)
    return torch.ops.npu_define.set_stream_limit(stream.stream_id, stream.device_index, 
                                                 stream.device_type, cube_num, vector_num)

lib.define("get_stream_limit(int stream_id, int device_index, int device_type) -> (Scalar, Scalar)")
has_side_effect(torch.ops.npu_define.get_stream_limit.default)
ori_npu_get_stream_limit = torch.npu.get_stream_limit

@torch.library.impl(lib, "get_stream_limit", "Meta")
def _get_stream_limit_meta(stream_id, device_index, device_type):
    return 0, 0

@torch.library.impl(lib, "get_stream_limit", "CompositeExplicitAutograd")
def _get_stream_limit_impl(stream_id, device_index, device_type):
    stream = torch_npu.npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    _dict = ori_npu_get_stream_limit(stream)
    return _dict['cube_core_num'], _dict['vector_core_num']

def _patch_npu_get_stream_limit(stream):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_get_stream_limit(stream)
    res = torch.ops.npu_define.get_stream_limit(stream.stream_id, stream.device_index, stream.device_type)
    cube, vector = res
    return {'cube_core_num': cube, 'vector_core_num': vector}

lib.define("reset_stream_limit(int stream_id, int device_index, int device_type) -> None")
has_side_effect(torch.ops.npu_define.reset_stream_limit.default)
ori_npu_reset_stream_limit = torch.npu.reset_stream_limit

@torch.library.impl(lib, "reset_stream_limit", "Meta")
def _reset_stream_limit_meta(stream_id, device_index, device_type):
    return None

@torch.library.impl(lib, "reset_stream_limit", "CompositeExplicitAutograd")
def _reset_stream_limit_impl(stream_id, device_index, device_type):
    stream = torch_npu.npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_reset_stream_limit(stream)

def _patch_npu_reset_stream_limit(stream):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_reset_stream_limit(stream)
    return torch.ops.npu_define.reset_stream_limit(stream.stream_id, stream.device_index, stream.device_type)