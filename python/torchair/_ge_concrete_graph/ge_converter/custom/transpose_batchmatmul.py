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
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import DataType, Tensor, TensorSpec
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support

@declare_supported(
    [
        Support(F16(32, 128), F16(128, 32)),
        Support(F16(16, 128), F16(128, 32), scale=I64(32,)),
    ]
)

@register_fx_node_ge_converter(torch.ops.npu.npu_transpose_batchmatmul.default)
def conveter_npu_npu_transpose_batchmatmul(
    input: Tensor,
    weight: Tensor,
    *,
    bias: Optional[Tensor] = None,
    offset_w: Optional[Tensor] = None,
    scale: Optional[Tensor] = None,
    meta_outputs: TensorSpec = None,
):
    """NB: npu::npu_trans_batchmatmul(Tensor input, Tensor weight, Tensor? bias=None, Tensor? scale=None) -> Tensor
    """
    if scale is None:
        if scale.dtype != DataType.DT_INT64:
            raise RuntimeError("torch.ops.aten.npu_linear.default ge_converter is only support DT_INT64 dtype!")

    return ge.TransposeBatchMatMul(input, weight, bias=bias, offset_w=offset_w, scale=scale, transpose_x1=False, transpose_x2=True)
