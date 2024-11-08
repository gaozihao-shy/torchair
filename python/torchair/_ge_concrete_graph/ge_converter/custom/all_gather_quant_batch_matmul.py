from typing import List, Optional

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec, DataType
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, \
    U8, BOOL, Support
from torchair._ge_concrete_graph.utils import _display_ge_type


@declare_supported(
    [
        Support(I8(1, 16, 128), I8(128, 64), F32(64), hcom="94430305206192", world_size=2, gather_axis=0,
            gather_output=False, output_dtype=torch.float16),
    ]
)
@register_fx_node_ge_converter(torch.ops.npu.npu_all_gather_quant_bmm.default)
def convert_npu_all_gather_quant_bmm(
    x1: Tensor,
    x2: Tensor,
    scale: Tensor,
    hcom: str,
    world_size: int,
    *,
    bias: Optional[Tensor] = None,
    pertoken_scale: Optional[Tensor] = None,
    output_dtype: Optional[torch.dtype] = None,
    gather_axis: int = 0,
    gather_output: bool = False,
    comm_turn: int = 0,
    meta_outputs: List[TensorSpec] = None
):
    transpose_x2 = False
    '''NB: npu::npu_all_gather_quant_bmm(Tensor x1, Tensor x2, Tensor scale, str hcom, int world_size, *,
       Tensor? bias=None, Tensor? pertoken_scale=None, ScalarType? output_dtype=None, int gather_axis=0,
       bool gather_output=False, int comm_turn=0) -> (Tensor, Tensor, Tensor)'''
    dtype = DataType.DT_FLOAT16
    if output_dtype is None or output_dtype == torch.int8:
        dtype = DataType.DT_INT8
    elif output_dtype == torch.float16:
        dtype = DataType.DT_FLOAT16
    elif output_dtype == torch.bfloat16:
        dtype = DataType.DT_BF16
    else:
        raise RuntimeError("Not supported output dtype " + str(output_dtype))
    check_dtype(x1, x2, scale, bias, pertoken_scale)
    return ge.AllGatherQuantBatchMatMul(x1,
                                        x2,
                                        scale,
                                        bias=bias,
                                        pertoken_scale=pertoken_scale,
                                        compress_index=None,
                                        dtype=dtype,
                                        group=hcom,
                                        rank_size=world_size,
                                        transpose_x2=transpose_x2,
                                        compress_info=[],
                                        gather_axis=gather_axis,
                                        comm_turn=comm_turn,
                                        gather_out_flag=gather_output)


def check_dtype(x1: Tensor, x2: Tensor, scale: Tensor, bias: Optional[Tensor] = None,
                pertoken_scale: Optional[Tensor] = None):
    if x1.dtype != DataType.DT_INT8:
        raise AssertionError(f'Dtype of x1 must be DT_INT8, but got {_display_ge_type(x1.dtype)}.')
    if x2.dtype != DataType.DT_INT8:
        raise AssertionError(f'Dtype of x2 must be DT_INT8, but got {_display_ge_type(x2.dtype)}.')

    if scale.dtype != DataType.DT_INT64 and scale.dtype != DataType.DT_UINT64 and \
        scale.dtype != DataType.DT_BF16 and scale.dtype != DataType.DT_FLOAT:
        raise AssertionError(f'Dtype of scale must be DT_INT64/DT_UINT64/DT_BF16/DT_FLOAT32, but got '\
                             f'{_display_ge_type(scale.dtype)}.')
    if bias is not None:
        if bias.dtype != DataType.DT_INT32 and bias.dtype != DataType.DT_BF16:
            raise AssertionError(f'Dtype of bias must be DT_INT32/DT_BF16, but got {_display_ge_type(bias.dtype)}.')

    if pertoken_scale is not None:
        if pertoken_scale.dtype != DataType.DT_FLOAT:
            raise AssertionError(f'Dtype of bias must be DT_FLOAT32, but got '\
                                 f'{_display_ge_type(pertoken_scale.dtype)}.')