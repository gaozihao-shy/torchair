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
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, BF16, F16, F64, I32, I16, \
    I64, I8, U8, BOOL, Support
from torchair._ge_concrete_graph.utils import dtype_promote


@declare_supported([
    Support(F16(2, 2), F32(2), F32(2), activate_left=False, quant_mode=0),
    Support(BF16(2, 2), F32(2), F32(2), activate_left=False, quant_mode=0),
])
@register_fx_node_ge_converter(torch.ops.npu.npu_swiglu_quant.default)
def conveter_aten_swiglu_quant_default(
        x: Tensor,
        quant_scale: Tensor,
        quant_offset: Tensor,
        activate_left: bool = False,
        quant_mode: int = 0,
        meta_outputs: TensorSpec = None):
    quant_mode_str = 'static'
    if quant_mode == 1:
        quant_mode_str = 'dynamic'

    return ge.DequantSwigluQuant(x, weight_scale=None, activation_scale=None, bias=None, quant_scale=quant_scale,
                                 quant_offset=quant_offset, activate_left=activate_left, quant_mode=quant_mode_str)
