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

@register_fx_node_ge_converter(torch.ops.npu.npu_rope_qk_rms_norm_k_store_kv_cache.default)
def conveter_npu_rope_qk_rms_norm_k_store_kv_cache_default(
    qkv: Tensor,
    sin: Tensor,
    cos: Tensor,
    gamma: Tensor,
    k_scale: Tensor,
    v_scale: Tensor,
    index: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    epsilon: float = 1e-5,
    q_head_num: int = 10,
    kv_head_num: int = 1,
    meta_outputs: List[TensorSpec] = None
):
    return ge.RopeQkRmsNormKStoreKvCache(qkv, sin, cos, gamma, k_scale, v_scale, index,
                                         k_cache, v_cache, epsilon=epsilon, q_head_num=q_head_num,
                                         kv_head_num=kv_head_num)
