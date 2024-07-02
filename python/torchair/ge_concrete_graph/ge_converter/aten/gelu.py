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
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter, declare_supported
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec
from torchair.ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support
from torchair.core.utils import logger

@declare_supported([
    Support(F16(4, 8), approximate="none"),
    Support(F32(4, 8), approximate="tanh"),
])
@register_fx_node_ge_converter(torch.ops.aten.gelu.default)
def conveter_aten_gelu_default(
    self: Tensor, *, approximate: str = "none", meta_outputs: TensorSpec = None
):
    """NB: aten::gelu(Tensor self, *, str approximate="none") -> Tensor"""
    if approximate not in ("none", "tanh"):
        logger.warning_once("Gelu only supports setting approximation to none or tanh.")
    return ge.GeluV2(self, approximate=approximate)


@register_fx_node_ge_converter(torch.ops.aten.gelu.out)
def conveter_aten_gelu_out(
    self: Tensor,
    *,
    approximate: str = "None",
    out: Tensor = None,
    meta_outputs: TensorSpec = None
):
    """NB: aten::gelu.out(Tensor self, *, str approximate="none", Tensor(a!) out) -> Tensor(a!)"""
    raise RuntimeError(
        "torch.ops.aten.gelu.out is redundant before pytorch 2.1.0,might be supported in future version.")
