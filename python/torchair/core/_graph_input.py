import sys
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Tuple
import torch
from torch import Tensor


def _get_base_format_from_shape(dim_list: List[int]):
    rank = len(dim_list)
    if rank == 4:
        return 0  # NCHW
    elif rank == 5:
        return 30  # NCDHW
    else:
        return 2  # ND


class InputType(Enum):
    USER_INPUT = 0
    PARAMETER = 1
    BUFFER = 2


@dataclass
class TensorDesc:
    origin_shape: List[int]
    origin_format: int
    storage_shape: List[int]
    storage_format: int
    addr: int
    size: int
    dtype: int


@dataclass
class RealTensorInfo:
    input_type: InputType
    tensor_desc: TensorDesc
    dim_gears: Dict[int, List[int]]


def _get_tensor_desc(real_tensor: Tensor):
    if not isinstance(real_tensor, Tensor):
        return None

    addr = real_tensor.data_ptr()
    dtype = real_tensor.dtype
    origin_shape = real_tensor.shape
    origin_format = _get_base_format_from_shape(origin_shape)
    if 'torch_npu' in sys.modules and real_tensor.is_npu:
        # CPU tensor does not have storage shape and storage format
        _torch_npu_module = sys.modules['torch_npu']
        from . import _npu_graph_executor as _npu_executor
        storage_shape = _npu_executor.GetNpuStorageSizes(real_tensor)
        storage_format = _torch_npu_module.get_npu_format(real_tensor)
        size = _torch_npu_module.get_storage_size(real_tensor) * real_tensor.element_size()
    else:
        storage_shape = origin_shape
        storage_format = origin_format
        size = real_tensor.numel() * real_tensor.element_size()
    tensor_desc = TensorDesc(origin_shape, origin_format, storage_shape, storage_format, addr, size, dtype)
    return tensor_desc


def _get_real_tensor_info(gm: torch.fx.GraphModule, inputs: List[torch.Tensor]):
    full_tensor_info_list = []
    for name, param in gm.named_parameters(remove_duplicate=False):
        full_tensor_info_list.append(RealTensorInfo(InputType.PARAMETER, _get_tensor_desc(param), None))
    for name, buffer in gm.named_buffers(remove_duplicate=False):
        full_tensor_info_list.append(RealTensorInfo(InputType.BUFFER, _get_tensor_desc(buffer), None))
    for input_i in inputs:
        full_tensor_info_list.append(RealTensorInfo(InputType.USER_INPUT, _get_tensor_desc(input_i), None))
    return full_tensor_info_list
