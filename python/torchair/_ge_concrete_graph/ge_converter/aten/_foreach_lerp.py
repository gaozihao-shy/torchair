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
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec
from torchair._ge_concrete_graph.utils import foreach_promote_int64


@register_fx_node_ge_converter(torch.ops.aten._foreach_lerp.Scalar)
def conveter_aten__foreach_lerp_scalar(
    self: List[Tensor],
    tensor1: List[Tensor],
    weight: Union[Number, Tensor],
    meta_outputs: List[TensorSpec] = None):
    """NB: aten::_foreach_lerp.Scalar(Tensor[] self, Tensor[] tensors1, Scalar weight) -> Tensor[]"""
    return ge.ForeachLerpScalar(self, tensor1, foreach_promote_int64(weight))


@register_fx_node_ge_converter(torch.ops.aten._foreach_lerp.List)
def conveter_aten__foreach_lerp_list(
    self: List[Tensor],
    tensor1: List[Tensor],
    weights: List[Tensor],
    meta_outputs: List[TensorSpec] = None):
    """NB: aten::_foreach_lerp.List(Tensor[] self, Tensor[] tensors1, Tensor[] weight) -> Tensor[]"""

    return ge.ForeachLerpList(self, tensor1, weights)