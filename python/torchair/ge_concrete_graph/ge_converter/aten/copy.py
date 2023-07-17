import torch
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec
from torch import contiguous_format, Generator, inf, memory_format, strided, Tensor
from torchair.ge_concrete_graph import ge_apis as ge
from typing import (
    Any,
    Callable,
    ContextManager,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    overload,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)
from torch.types import (
    _bool,
    _complex,
    _device,
    _dtype,
    _float,
    _int,
    _layout,
    _qscheme,
    _size,
    Device,
    Number,
    SymInt,
)


@register_fx_node_ge_converter(torch.ops.aten.copy.default)
def conveter_aten_copy_default(
   self: Tensor,
   src: Tensor,
   *,
   non_blocking: bool = False,
   out: Tensor = None,
   meta_outputs: Any = None):
   # GE图是不允许夸device拷贝的（如果确实存在，应当断图），故aten的copy在ge图中语义退化为同一device上值的拷贝
   return ge.Identity(src)


