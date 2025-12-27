from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload,
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, \
    U8, BOOL, Support
from torchair._ge_concrete_graph.utils import dtype_promote


@register_fx_node_ge_converter(torch.ops.npu_inference.npu_qkv_rms_norm_rope_cache.default)
def conveter_npu_qkv_rms_norm_rope_cache_default(
    qkv: Tensor,
    q_gamma: Tensor,
    k_gamma: Tensor,
    cos: Tensor,
    sin: Tensor,
    index: Tensor,
    q_out: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    k_scale: Optional[Tensor] = None,
    v_scale: Optional[Tensor] = None,
    k_offset: Optional[Tensor] = None,
    v_offset: Optional[Tensor] = None,
    qkv_size: List[int] = [],
    head_nums: List[int] = [],
    epsilon: float = 1e-6,
    cache_mode: str = "PA_NZ",
    is_output_qkv: bool = False,
    meta_outputs: Any = None
):
    return ge.QkvRmsNormRopeCache(qkv, q_gamma, k_gamma, cos, sin, index, q_out, k_cache, v_cache,
                                 k_rope_scale=k_scale, c_kv_scale=v_scale, k_offset=k_offset, 
                                 v_offset=v_offset, qkv_size=qkv_size, head_nums=head_nums, 
                                 epsilon=epsilon, cache_mode=cache_mode, is_output_qkv=is_output_qkv)
