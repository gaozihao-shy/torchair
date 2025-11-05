from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload,
)

import sys
import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter, declare_supported
from torchair.ge._ge_graph import Tensor, TensorSpec, torch_type_to_ge_type
from torchair._ge_concrete_graph.utils import dtype_promote
from torchair._ge_concrete_graph.supported_declaration import F32, Support, I32, BOOL


@declare_supported(
    [
        Support(x = F32(3, 4), k = 1, finished = BOOL(3), renorm = 0, output_softmax=False),
    ]
)
@register_fx_node_ge_converter(torch.ops.npu.npu_moe_gating_top_k_softmax_v2.default)
def conveter_npu_moe_gating_top_k_softmax_default(
        x: Tensor,
        *,
        k: int = 1,
        finished: Optional[Tensor] = None,
        renorm: Optional[int] = 0,
        output_softmax: Optional[bool] = False,
        meta_outputs: TensorSpec = None,
):
    """- func: npu_moe_gating_top_k_softmax_v2(Tensor x, *, int k=1, Tensor? finished=None, 
    int? renorm=0, bool? output_softmax=False) -> (Tensor, Tensor, Tensor)
    """
    return ge.MoeGatingTopKSoftmax(
        x = x, k = k, finished = finished, renorm = renorm, output_softmax = output_softmax)