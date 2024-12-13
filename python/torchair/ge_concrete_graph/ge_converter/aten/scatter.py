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
from torchair.ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, I64, I32, I16, I64, Support
from torchair.ge_concrete_graph.utils import dtype_promote


def _conv_scatter_and_transpose(self, index, src, dim):
    self_dim = self.rank
    dim1 = self_dim - 1
    # 保证dim非复数规则和单算子保持一致
    if dim < 0:
        dim0 = (dim + self_dim) if ((dim + self_dim) >= 0) else 0
    else:
        dim0 = dim if dim < self_dim else dim1

    if dim0 != dim1:
        # 把dim那个维度和-1维度交换、v2接口入参需要保证dim=-1
        perm_list = [i for i in range(self_dim)]
        perm_list[dim1], perm_list[dim0] = perm_list[dim0], perm_list[dim1]
        self = ge.Transpose(self, perm_list)
        index = ge.Transpose(index, perm_list)
        src = ge.Transpose(src, perm_list)
        res = ge.ScatterElementsV2(self, index, src, axis=dim1)
        return ge.Transpose(res, perm_list)
    else:
        return ge.ScatterElementsV2(self, index, src, axis=dim)


@declare_supported(
    [
        Support(F32(20, 20, 30), 0, I64(20, 20, 2, value_range=(0, 20)), 2.0),
        Support(F16(20, 20, 30), 0, I64(20, 20, 30, value_range=(0, 20)), 7),
        Support(F16(20, 20, 30), -1, I64(20, 20, 30, value_range=(0, 20)), 7),
        Support(F16(20, 20, 30), -3, I64(20, 20, 30, value_range=(0, 20)), 7),
        Support(F16(20, 20), 0, I64(20, 20, value_range=(0, 20)), -2),
        Support(F16(20, 20), 1, I64(20, 20, value_range=(0, 20)), 5),
        Support(F16(20, 20), -1, I64(20, 20, value_range=(0, 20)), -2),
        Support(F16(20, 20), -2, I64(20, 20, value_range=(0, 20)), 5),
    ]
)
@register_fx_node_ge_converter(torch.ops.aten.scatter.value)
def conveter_aten_scatter_value(
        self: Tensor,
        dim: int,
        index: Tensor,
        value: Union[Number, Tensor],
        meta_outputs: TensorSpec = None,
):
    """NB: aten::scatter.value(Tensor self, int dim, Tensor index, Scalar value) -> Tensor"""
    src = ge.Fill(ge.Shape(index), ge.Cast(value, dst_type=self.dtype))
    return _conv_scatter_and_transpose(self, index, src, dim)


@declare_supported(
    [
        Support(F32(2, 2), 0, I64(2, 2, value_range=(0, 2)), F32(2, 2)),
        Support(F32(2, 2), 1, I64(2, 2, value_range=(0, 2)), F32(2, 2)),
        Support(F32(2, 2), -1, I64(2, 2, value_range=(0, 2)), F32(2, 2)),
        Support(F32(2, 2), -2, I64(2, 2, value_range=(0, 2)), F32(2, 2)),
        Support(F32(2, 2, 2), 0, I64(2, 2, 2, value_range=(0, 2)), F32(2, 2, 2)),
        Support(F32(2, 2, 2), 2, I64(2, 2, 2, value_range=(0, 2)), F32(2, 2, 2)),
        Support(F32(2, 2, 2), -3, I64(2, 2, 2, value_range=(0, 2)), F32(2, 2, 2)),
    ]
)
@register_fx_node_ge_converter(torch.ops.aten.scatter.src)
def conveter_aten_scatter_src(
        self: Tensor, dim: int, index: Tensor, src: Tensor, meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.src(Tensor self, int dim, Tensor index, Tensor src) -> Tensor"""
    return _conv_scatter_and_transpose(self, index, src, dim)


@register_fx_node_ge_converter(torch.ops.aten.scatter.reduce)
def conveter_aten_scatter_reduce(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    *,
    reduce: str,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.reduce(Tensor self, int dim, Tensor index, Tensor src, *, str reduce) -> Tensor"""
    raise NotImplementedError("torch.ops.aten.scatter.reduce ge_converter is not implemented!")


@register_fx_node_ge_converter(torch.ops.aten.scatter.value_reduce)
def conveter_aten_scatter_value_reduce(
    self: Tensor,
    dim: int,
    index: Tensor,
    value: Union[Number, Tensor],
    *,
    reduce: str,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.value_reduce(Tensor self, int dim, Tensor index, Scalar value, *, str reduce) -> Tensor"""
    raise NotImplementedError("torch.ops.aten.scatter.value_reduce ge_converter is not implemented!")


@register_fx_node_ge_converter(torch.ops.aten.scatter.src_out)
def conveter_aten_scatter_src_out(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    *,
    out: Tensor = None,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.src_out(Tensor self, int dim, Tensor index, Tensor src, *, Tensor(a!) out) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.scatter.src_out ge_converter is not implemented!")


@register_fx_node_ge_converter(torch.ops.aten.scatter.value_out)
def conveter_aten_scatter_value_out(
    self: Tensor,
    dim: int,
    index: Tensor,
    value: Union[Number, Tensor],
    *,
    out: Tensor = None,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.value_out(Tensor self, int dim, Tensor index, Scalar value, *, Tensor(a!) out) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.scatter.value_out ge_converter is not implemented!")


@register_fx_node_ge_converter(torch.ops.aten.scatter.reduce_out)
def conveter_aten_scatter_reduce_out(
    self: Tensor,
    dim: int,
    index: Tensor,
    src: Tensor,
    *,
    reduce: str,
    out: Tensor = None,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.reduce_out(Tensor self, int dim, Tensor index, Tensor src, *, str reduce, Tensor(a!) out) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.scatter.reduce_out ge_converter is not implemented!")


@register_fx_node_ge_converter(torch.ops.aten.scatter.value_reduce_out)
def conveter_aten_scatter_value_reduce_out(
    self: Tensor,
    dim: int,
    index: Tensor,
    value: Union[Number, Tensor],
    *,
    reduce: str,
    out: Tensor = None,
    meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.value_reduce_out(Tensor self, int dim, Tensor index, Scalar value, *, str reduce, Tensor(a!) out) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.scatter.value_reduce_out ge_converter is not implemented!")


@register_fx_node_ge_converter(torch.ops.aten.scatter.dimname_src)
def conveter_aten_scatter_dimname_src(
    self: Tensor, dim: str, index: Tensor, src: Tensor, meta_outputs: TensorSpec = None
):
    """NB: aten::scatter.dimname_src(Tensor self, str dim, Tensor index, Tensor src) -> Tensor"""
    raise NotImplementedError("torch.ops.aten.scatter.dimname_src ge_converter is not implemented!")


@register_fx_node_ge_converter(torch.ops.aten.scatter.dimname_value)
def conveter_aten_scatter_dimname_value(
    self: Tensor,
    dim: str,
    index: Tensor,
    value: Union[Number, Tensor],
    meta_outputs: TensorSpec = None,
):
    """NB: aten::scatter.dimname_value(Tensor self, str dim, Tensor index, Scalar value) -> Tensor"""
    raise NotImplementedError("torch.ops.aten.scatter.dimname_value ge_converter is not implemented!")
