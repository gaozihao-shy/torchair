from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload, Optional
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec, DataType, torch_dtype_value_to_ge_type, \
    torch_dtype_value_to_ge_proto_type
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, BF16, F64, I32, I16, I64, \
    I8, U8, BOOL, Support
from torchair._ge_concrete_graph.utils import dtype_promote

def generate_perm(dim):
    """generate perm with tranpose last two dim"""
    return  list(range(dim-2)) + [dim-1, dim-2]

@register_fx_node_ge_converter(torch.ops.npu_inference.npu_fused_quant_matmul.default)
def conveter_npu_npu_fused_quant_matmul(
    x1: Tensor,
    x2: Tensor,
    scale: Tensor,
    *,
    offset: Optional[Tensor] = None,
    pertoken_scale: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    x3: Optional[Tensor] = None,
    fused_op_type: Optional[str] = "",
    output_dtype: int = None,
    x1_dtype: int = None,
    x2_dtype: int = None,
    pertoken_scale_dtype: int = None,
    scale_dtype: int = None,
    x3_dtype: int = None,
    group_sizes: Optional[List[int]] = None,
    y_scale: Optional[Tensor] = None,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    meta_outputs: TensorSpec = None
):
    """NB: npu::npu_fused_quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, Tensor? offset=None,
            Tensor? pertoken_scale=None, Tensor? bias=None, Tensor? x3=None, str fused_op_type='',
            int? output_dtype=None, int? x1_dtype=None, int? x2_dtype=None, int? pertoken_scale_dtype=None,
            int? scale_dtype=None, int? x3_dtype=None, int[]? group_sizes=None, Tensor? y_scale=None) -> Tensor
    """
    if output_dtype is None:
        output_dtype = 1
    dtype = torch_dtype_value_to_ge_type(output_dtype)
    if scale is not None and scale.dtype == DataType.DT_UINT64:
        scale = ge.Bitcast(scale, type=DataType.DT_UINT64)

    is_1952 = True
    if is_1952 and x2.dtype == DataType.DT_INT32:
        perm = generate_perm(x2.rank)
        trans_x2 = ("Transpose" in x2.tensor)
        if trans_x2:
            x2 = ge.Transpose(x2, perm)
        x2 = ge.Bitcast(x2, type=DataType.DT_INT4, keep_dim=True)
        if trans_x2:
            x2 = ge.Transpose(x2, perm)
    group_size = 0
    out = ge.FusedQuantMatMul(x1,
                              x2,
                              bias=bias,
                              x1_scale=pertoken_scale,
                              x2_scale=scale,
                              y_scale=y_scale,
                              x1_offset=None,
                              x2_offset=offset,
                              y_offset=None,
                              x2_table=None,
                              x3=x3,
                              dtype=dtype,
                              transpose_x1=False,
                              transpose_x2=False,
                              group_size=group_size,
                              fused_op_type=fused_op_type)
    out.desc.dtype = torch_dtype_value_to_ge_proto_type(output_dtype)
    return out