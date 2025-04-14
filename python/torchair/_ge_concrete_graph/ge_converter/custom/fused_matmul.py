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
from torchair._ge._concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import DataType, Tensor, TensorSpec
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support

@register_fx_node_ge_converter(torch.ops.npu.npu_fused_matmul.default)
def conveter_npu_npu_fused_matmul(
    c_input: Tensor,
    weight: Tensor,
    v_input: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    op_type: Optional[str] = "",
    enable_hf32: Optional[bool] = False,
    meta_outputs: TensorSpec = None,
):
    """NB: npu::npu_fused_matmul(Tensor c_input, Tensor weight, *, Tensor? v_input=None, Tensor? bias=None, str op_type="", bool enable_hf32=False) -> Tensor
    """

    return ge.FusedMatMul(c_input, weight, v_input=v_input, bias=bias, op_type=op_type, enable_hf32=enable_hf32)