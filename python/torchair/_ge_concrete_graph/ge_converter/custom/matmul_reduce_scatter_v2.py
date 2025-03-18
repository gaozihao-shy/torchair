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
from torchair.ge._ge_graph import Tensor, TensorSpec, DataType
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support


@declare_supported(
    [
        Support(F16(1024, 1024), F16(1024, 1024), hcom="94430305206192", world_size=8, reduce_op="sum", comm_turn=0),
    ]
)
@register_fx_node_ge_converter(torch.ops.npu.npu_quant_mm_reduce_scatter.default)
def convert_npu_quant_mm_reduce_scatter(
    self: Tensor,
    x2: Tensor,
    hcom: str,
    world_size: int,
    reduce_op: str = 'sum',
    bias: Optional[Tensor] = None,
    x1_scale: Optional[Tensor] = None,
    x2_scale: Optional[Tensor] = None,
    quant_scale: Optional[Tensor] = None,
    comm_turn: int = 0,
    block_size: int = 0,
    block_axis: int = -1,
    is_amax_out: bool = False,
    y_dtype: int = 0,
    meta_outputs: TensorSpec = None
):
    transpose_x1 = False
    transpose_x2 = False
    '''NB: npu::npu_quant_mm_reduce_scatter(Tensor self, Tensor x2, str hcom,
       int world_size, *, str reduce_op='sum', Tensor? bias=None, Tensor? x1_scale=None, Tensor? x2_scale=None, Tensor? quant_scale=None, int comm_turn=0, int block_size=0, int block_axis=-1, bool is_amax_out=False, int y_dtype=0) -> (Tensor, Tensor)'''
    check_dtype(self, x2, bias=bias)
    return ge.MatmulReduceScatterV2(self,
                                  x2,
                                  bias=bias,
                                  x1_scale=x1_scale,
                                  x2_scale=x2_scale,
                                  quant_scale=quant_scale,
                                  group=hcom,
                                  reduce_op=reduce_op,
                                  is_trans_a=transpose_x1,
                                  is_trans_b=transpose_x2,
                                  comm_turn=comm_turn,
                                  block_size=block_size,
                                  block_axis=block_axis,
                                  is_amax_out=is_amax_out,
                                  y_dtype=y_dtype)


def check_dtype(x1: Tensor, x2: Tensor, bias: Optional[Tensor]):
    if (x1.dtype != x2.dtype) and (x1.dtype == DataType.DT_FLOAT16 or x1.dtype == DataType.DT_BF16 or x1.dtype == DataType.DT_HIFLOAT8):
        raise AssertionError(f"Type of x1:{x1.dtype} and x2:{x2.dtype} must be same.")