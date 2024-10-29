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

import numpy as np
import torch
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, BF16, F32, F16, I32, Support
from torchair._ge_concrete_graph.utils import dtype_promote


@declare_supported([
    Support(F32(5, 8), I32(5), None, None, None, None),
    Support(F16(5, 8), I32(5), None, None, None, None),
    Support(BF16(5, 8), I32(5), None, None, None, None),
    Support(F32(5, 8), I32(15), F32(15, 8), F32(5, 3), I32(5, 3), F32(3, 8)),
    Support(F16(5, 8), I32(15), F16(15, 8), F16(5, 3), I32(5, 3), F16(3, 8)),
    Support(BF16(5, 8), I32(15), BF16(15, 8), BF16(5, 3), I32(5, 3), BF16(3, 8)),
])

@register_fx_node_ge_converter(torch.ops.npu.npu_moe_finalize_routing_backward.default)
def conveter_npu_moe_finalize_routing_backward_default(
    grad_y: Tensor,
    expanded_row_idx: Tensor,
    expanded_x: Optional[Tensor] = None,
    scales: Optional[Tensor] = None,
    expert_idx: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    drop_pad_mode: Optional[int] = 0,
    active_num: Optional[int] = 0,
    expert_num: Optional[int] = 0,
    expert_capacity: Optional[int] = 0,
    meta_outputs: TensorSpec = None
):
    '''NB: npu::npu_moe_finalize_routing_backward(Tensor grad_y, Tensor expanded_row_idx, Tensor? expanded_x, 
    Tensor? scales, Tensor? expert_idx, Tensor? bias, int? drop_pad_mode=0, int? active_num=0, int? expert_num=0, 
    int? expert_capacity=0) -> (Tensor, Tensor)'''
    return ge.MoeFinalizeRoutingV2Grad(grad_y, expanded_row_idx, expanded_x, scales, expert_idx, bias,
                                       drop_pad_mode=drop_pad_mode, active_num=active_num, expert_num=expert_num,
                                       expert_capacity=expert_capacity)
