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
        Support(F16(32, 32, 512), F16(32, 512, 128), None, None, None, perm_x1=[0,1], None, perm_y=[0,1]),
        Support(F16(32, 32, 512), F16(32, 512, 128), None, None, scale=I8(1, 1, 4096), perm_x1=[0,1], None, perm_y=[0,1]),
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
    perm_x1: Optional[List[int]] = None, 
    perm_x2: Optional[List[int]] = None, 
    perm_y: Optional[List[int]] = None, 
    offset_x: Optional[int] = 0,
    meta_outputs: TensorSpec = None,
):
    """NB: npu::npu_trans_batchmatmul(Tensor input, Tensor weight, Tensor? bias=None, Tensor? offset_w=None, Tensor? scale=None,
    int[]? perm_x1=None, int[]? perm_x2=None, int[]? perm_y=None, int offset_x=0) -> Tensor
    """

    return ge.TransposeBatchMatMul(input, weight, bias=bias, offset_w=offset_w, scale=scale, perm_x1=perm_x1, 
        perm_x2=perm_x2, perm_y=perm_y, offset_x=offset_x)