from typing import (
    Any,
    Callable,
    ContextManager,
    Iterator,
    List,
    Literal,
    Sequence,
    Tuple,
    TypeVar,
    overload,
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter, declare_supported
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec
from torchair.ge_concrete_graph.supported_declaration import _TypedTensor, F16, Support


@declare_supported([
    Support(F16(8, ), num_experts=6),
    Support(F16(56, ), num_experts=2),
    Support(F16(8, ), num_experts=0),
])
@register_fx_node_ge_converter(torch.ops.npu.moe_compute_expert_tokens.default)
def conveter_moe_compute_expert_tokens(
    sorted_expert_for_source_row: Tensor,
    num_experts: int,
    meta_outputs: TensorSpec = None,
):
    """NB: npu::moe_compute_expert_tokens(Tensor sorted_expert_for_source_row, int32 num_experts) -> Tensor"""
    return ge.MoeComputeExpertTokens(sorted_expert_for_source_row, num_experts)
