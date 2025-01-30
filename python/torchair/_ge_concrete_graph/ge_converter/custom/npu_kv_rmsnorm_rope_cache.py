from typing import (
    Any,
    Callable,
    ContextManager,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    overload,
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter, declare_supported
from torchair.ge._ge_graph import Tensor, TensorSpec
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, BF16, F16, F64, I32, I16, \
    I64, I8, U8, BOOL, Support
from torchair._ge_concrete_graph.utils import dtype_promote

@declare_supported([
    Support(F16(64,1,1,512), F16(512), F16(64,1,1,64),
            F16(64,1,1,64), I64(64), F16(64,1,288,64),
            F16(64,1,288,64), epsilon=1e-5)])
@register_fx_node_ge_converter(torch.ops.npu.npu_kv_rmsnorm_rope_cache.default)
def conveter_aten_kv_rmsnorm_rope_cache_default(
        kv: Tensor,
        gamma: Tensor,
        cos: Tensor,
        sin: Tensor,
        index: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        epsilon: float=1e-5,
        meta_outputs: TensorSpec = None):
    return ge.KvRmsNormRopeCache(kv, gamma, cos, sin, index, k_cache, v_cache, epsilon=epsilon)

