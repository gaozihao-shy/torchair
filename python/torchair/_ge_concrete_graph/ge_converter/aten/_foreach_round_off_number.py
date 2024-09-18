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
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, BF16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support
from torchair._ge_concrete_graph.utils import dtype_promote


def split_float_int_tensor(self: List[Tensor]):
    int_idx = []
    int_tensor = []
    float_tensor = []
    for id, a in enumerate(self):
        if self[id].dtype in [DataType.DT_INT8, DataType.DT_UINT8, DataType.DT_INT16, DataType.DT_INT32, DataType.DT_UINT32, DataType.DT_INT64, DataType.DT_UINT64]:
            int_idx.append(id)
            int_tensor.append(a)
        else:
            float_tensor.append(a)
    return int_idx, int_tensor, float_tensor


@declare_supported([
    Support([F32(2,2)]),
    Support([F16(2,2), BF16(2,2)]),
])
@register_fx_node_ge_converter(torch.ops.aten._foreach_floor.default)
def conveter_aten__foreach_floor_default(self: List[Tensor], roundMode: int = 2, meta_outputs: List[TensorSpec] = None):
    """NB: aten::_foreach_floor(Tensor[] self, Int roundMode=2) -> Tensor[]"""
    int_id, int_tensor, float_tensor = split_float_int_tensor(self)
    if len(float_tensor):
        out = ge.ForeachRoundOffNumber(float_tensor, roundMode=roundMode)
        for i in range(len(int_id)):
            out.insert(int_id[i], int_tensor[i])
        return out
    else:
        return self


@declare_supported([
    Support([F32(2, 2), F16(2, 2), BF16(2, 2)]),
    Support([I32(2, 2), I64(2, 2)]),
])
@register_fx_node_ge_converter(torch.ops.aten._foreach_frac.default)
def conveter_aten__foreach_frac_default(self: List[Tensor], roundMode: int = 7, meta_outputs: List[TensorSpec] = None):
    """NB: aten::_foreach_frac(Tensor[] self, Int roundMode=7) -> Tensor[]"""
    int_id, int_tensor, float_tensor = split_float_int_tensor(self)
    out = ge.ForeachRoundOffNumber(float_tensor, roundMode=roundMode)
    for i in range(len(int_id)):
        out.insert(int_id[i], ge.ZerosLike(int_tensor[i]))
    return out


@declare_supported([
    Support([F32(2,2)]),
    Support([F16(2,2), BF16(2,2)]),
])
@register_fx_node_ge_converter(torch.ops.aten._foreach_ceil.default)
def conveter_aten__foreach_ceil_default(self: List[Tensor], roundMode: int = 3, meta_outputs: List[TensorSpec] = None):
    """NB: aten::_foreach_ceil(Tensor[] self, Int roundMode=3) -> Tensor[]"""
    return ge.ForeachRoundOffNumber(self, roundMode=roundMode)


@declare_supported([
    Support([F32(2,2), F16(2,2), BF16(2,2)]),
    Support([I32(2,2), I64(2,2)]),
])
@register_fx_node_ge_converter(torch.ops.aten._foreach_round.default)
def conveter_aten__foreach_round_default(self: List[Tensor], roundMode: int = 4, meta_outputs: List[TensorSpec] = None):
    """NB: aten::_foreach_round(Tensor[] self, Int roundMode=4) -> Tensor[]"""
    int_id, int_tensor, float_tensor = split_float_int_tensor(self)
    if len(float_tensor):
        out = ge.ForeachRoundOffNumber(float_tensor, roundMode=roundMode)
        for i in range(len(int_id)):
            out.insert(int_id[i], int_tensor[i])
        return out
    else:
        return self


@declare_supported([
    Support([F32(2,2)]),
    Support([F16(2,2), BF16(2,2)]),
])
@register_fx_node_ge_converter(torch.ops.aten._foreach_trunc.default)
def conveter_aten__foreach_trunc_default(self: List[Tensor], roundMode: int = 5, meta_outputs: List[TensorSpec] = None):
    """NB: aten::_foreach_trunc(Tensor[] self, Int roundMode=5) -> Tensor[]"""
    return ge.ForeachRoundOffNumber(self, roundMode=roundMode)

