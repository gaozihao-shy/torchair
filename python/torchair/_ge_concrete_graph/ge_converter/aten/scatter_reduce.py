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
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support, T, BF16


@declare_supported(
    [
        Support(F32(3, 5), 0, T([[0, 1, 2, 0, 0], [2, 0, 0, 1, 2]], dtype=torch.int64), F32(2, 5), "sum"),
        Support(F16(3, 5), 0, T([[0, 1, 2, 0, 0], [2, 0, 0, 1, 2]], dtype=torch.int64), F16(2, 5), "prod"),
        Support(BF16(3, 5), 0, T([[0, 1, 2, 0, 0], [2, 0, 0, 1, 2]], dtype=torch.int64), BF16(2, 5), "mean")
    ]
)
@register_fx_node_ge_converter(torch.ops.aten.scatter_reduce.two)
def conveter_aten_scatter_reduce_two(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    reduce: str,
    *,
    include_self: bool = True,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor"""
    if (not include_self):
        return ge.ScatterElements(self, index, src, axis=dim)

    if (reduce == "sum"):
        return ge.ScatterElements(self, index, src, axis=dim, reduction='add')
    elif (reduce == "prod"):
        return ge.ScatterElements(self, index, src, axis=dim, reduction='mul')
    elif (reduce == "mean"):
        res = ge.ScatterElements(self, index, src, axis=dim, reduction='add')
        counts = ge.Fill(ge.Shape(res), ge.Cast(include_self, dst_type=self.dtype))
        src_cnt = ge.Fill(ge.Shape(src), ge.Cast(include_self, dst_type=self.dtype))
        counts_ = ge.ScatterElements(counts, index, src_cnt, axis=dim, reduction='add')
        return ge.RealDiv(res, counts_)
    else:
        raise RuntimeError(f"torch.ops.aten.scatter_reduce.two not support the reduce type {reduce}!")


@register_fx_node_ge_converter(torch.ops.aten.scatter_reduce.two_out)
def conveter_aten_scatter_reduce_two_out(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    reduce: str,
    *,
    include_self: bool = True,
    out: Tensor = None,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)"""
    raise RuntimeError("torch.ops.aten.scatter_reduce.two_out ge_converter is not supported!")
