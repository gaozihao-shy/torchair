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
from torchair.ge._ge_graph import Tensor, TensorSpec, DataType
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, \
    I8, U8, BOOL, Support, T, BF16
from torchair._ge_concrete_graph.utils import dtype_promote


@declare_supported(
    [
        Support(F32(20, 20, 30), 1, I64(20, 20, 20, value_range=(0, 20)), F32(20, 20, 20), "sum"),
        Support(F32(20, 20, 30), 1, I64(20, 20, 2, value_range=(0, 20)), F32(20, 20, 2), "sum", include_self=False),
        Support(F16(10, 10, 15), 0, I64(10, 7, 5, value_range=(0, 10)), F16(10, 7, 5), "prod"),
        Support(F16(20, 20, 30), 0, I64(20, 14, 9, value_range=(0, 20)), F16(20, 14, 9), "prod", include_self=False),
        Support(BF16(5, 5, 5), 2, I64(5, 5, 2, value_range=(0, 5)), BF16(5, 5, 2), "mean"),
        Support(F16(20, 20), 1, I64(20, 20, value_range=(0, 20)), F16(20, 20), "mean", include_self=False),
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
    if (reduce == "sum"):
        return _aten_scatter_reduce_add(self, dim, index, src, include_self)
    elif (reduce == "prod"):
        return _aten_scatter_reduce_prod(self, dim, index, src, include_self)
    elif (reduce == "mean"):
        return _aten_scatter_reduce_mean(self, dim, index, src, include_self)
    else:
        raise NotImplementError(f"torch.ops.aten.scatter_reduce.two not support the reduce type {reduce}!")


def _aten_scatter_reduce_add(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    include_self: bool = True
):
    if dim < 0:
        dim += self.rank
    last_dim = -1 + self.rank
    if (not include_self):
        src_temp = ge.Fill(ge.Shape(src), ge.Cast(include_self, dst_type=self.dtype))
        data = ge.ScatterElements(self, index, src_temp, axis=dim)
        self = data
    if dim != last_dim:
        if self.symsize == index.symsize:
            perm = []
            for i in range(self.rank):
                perm.append(i)
            perm[dim], perm[last_dim] = perm[last_dim], perm[dim]
            perm = dtype_promote(perm, target_dtype=DataType.DT_INT64)
            
            transpose_self = ge.Transpose(self, perm)
            transpose_idx = ge.Transpose(index, perm)
            transpose_src = ge.Transpose(src, perm)
            res = ge.ScatterElementsV2(transpose_self, transpose_idx, transpose_src, axis=last_dim, reduction='add')
            return ge.Transpose(res, perm)
        else:
            return ge.ScatterElements(self, index, src, axis=dim, reduction='add')

    return ge.ScatterElementsV2(self, index, src, axis=dim, reduction='add')


def _aten_scatter_reduce_prod(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    include_self: bool = True
):
    if (not include_self):
        src_temp = ge.Fill(ge.Shape(src), ge.Cast(True, dst_type=self.dtype))
        data = ge.ScatterElements(self, index, src_temp, axis=dim)
        return ge.ScatterElements(data, index, src, axis=dim, reduction='mul')

    return ge.ScatterElements(self, index, src, axis=dim, reduction='mul')


def _aten_scatter_reduce_mean(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    include_self: bool = True
):
    res = _aten_scatter_reduce_add(self, dim, index, src, include_self)

    counts = ge.Fill(ge.Shape(self), ge.Cast(include_self, dst_type=self.dtype))
    src_cnt = ge.Fill(ge.Shape(src), ge.Cast(True, dst_type=self.dtype))
    counts_ = ge.ScatterElements(counts, index, src_cnt, axis=dim, reduction='add')
    counts_res = ge.MaskedFill(counts_, ge.Equal(counts_, counts), 1.)
    
    if self.dtype in [DataType.DT_INT8, DataType.DT_INT32, DataType.DT_INT64]:
        return ge.FloorDiv(res, counts_res)

    return ge.RealDiv(res, counts_res)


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

