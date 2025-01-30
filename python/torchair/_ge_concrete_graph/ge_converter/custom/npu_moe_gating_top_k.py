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

import sys
import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter, declare_supported
from torchair.ge._ge_graph import Tensor, TensorSpec, torch_type_to_ge_type
from torchair._ge_concrete_graph.utils import dtype_promote
from torchair._ge_concrete_graph.supported_declaration import F16, BF16, F32, Support, I32, BOOL


@declare_supported(
    [
        Support(F32(16, 256), F32(256,), k=1, k_group=1, group_count=1, group_select_mode=0, renorm=0, norm_type=0, y2_flag=False, routed_scaling_factor=1.0, eps=1e-20),
        Support(F16(16, 256), F16(256,), k=1, k_group=1, group_count=1, group_select_mode=0, renorm=0, norm_type=0, y2_flag=False, routed_scaling_factor=1.0, eps=1e-20),
        Support(BF16(16, 256), BF16(256,), k=1, k_group=1, group_count=1, group_select_mode=0, renorm=0, norm_type=0, y2_flag=False, routed_scaling_factor=1.0, eps=1e-20),
    ]
)


@register_fx_node_ge_converter(torch.ops.npu.npu_moe_gating_top_k.default)
def conveter_npu_moe_gating_top_k_default(
        x: Tensor,
        bias: Optional[Tensor] = None,
        k: int = 1,
        k_group:int = 1,
        group_count:int = 1,
        group_select_mode:int=0,
        renorm:int = 0,
        norm_type:int = 0,
        y2_flag:bool = False,
        routed_scaling_factor:float = 1.0,
        eps:float = 1e-20,
        meta_outputs: List[TensorSpec] = None,
):
    """NB: func: npu_moe_gating_top_k(Tensor x, Tensor? bias=None, int k=0, int k_group=1, int group_count=1, int group_select_mode=0, int renorm=0, int norm_type=0, bool y2_flag=False, float routed_scaling_factor=1.0, float eps=1e-20) -> (Tensor, Tensor, Tensor)
    -> (Tensor, Tensor, Tensor)
    """
    return ge.MoeGatingTopK(x, bias, k=k, k_group=k_group, group_count=group_count, group_select_mode=group_select_mode, renorm=renorm, norm_type=norm_type, y2_flag=y2_flag, routed_scaling_factor=routed_scaling_factor, eps=eps)

