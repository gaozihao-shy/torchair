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
from torchair.ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec, DataType
from torchair.ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, BOOL, \
    Support
from torchair.ge_concrete_graph.utils import dtype_promote


@declare_supported([
    Support([F16(8192, 320)], [F16(320, 2560)], [F16(2560)], None, None, None, None, None, split_item=0),
    Support([F16(8192, 320), F16(8192, 320), F16(8192, 320)],
            [F16(320, 2560), F16(320, 2560), F16(320, 2560)],
            [F16(2560), F16(2560), F16(2560)],
            None, None, None, None, None, split_item=0),
])
@register_fx_node_ge_converter(torch.ops.npu.npu_gmm_tensor.default)
def conveter_npu_npu_gmm_tensor(
    x: Tensor,
    weight: Tensor,
    group_list: Tensor,
    *,
    bias: Optional[Tensor] = None,
    group_type: Optional[int] = -1,
    meta_outputs: TensorSpec = None,
):
    """NB: npu::npu_gmm_tensor(Tensor x, Tensor weight, Tensor group_list, *, Tensor? bias=None, int? group_type=-1)
        -> Tensor
    """
    x_dtype = x.dtype

    if bias is None:
        if x_dtype == DataType.DT_BF16:
            bias = [ge.Fill([0], ge.Cast(0., dst_type=DataType.DT_FLOAT))]
        elif x_dtype == DataType.DT_UINT8:
            bias = [ge.Fill([0], ge.Cast(0., dst_type=DataType.DT_INT32))]
        else:
            bias = [ge.Fill([0], ge.Cast(0., dst_type=x_dtype))]

    scale = [ge.Fill([0], ge.Cast(0., dst_type=DataType.DT_UINT64))]
    offset = [ge.Fill([0], ge.Cast(0., dst_type=DataType.DT_FLOAT))]
    antiquant_scale = [ge.Fill([0], ge.Cast(0., dst_type=x_dtype))]
    antiquant_offset = [ge.Fill([0], ge.Cast(0., dst_type=x_dtype))]

    return ge.GroupedMatmul([x], [weight], bias, scale, offset, antiquant_scale, antiquant_offset, group_list,
                            size_of_y=1, split_item=3, group_type=group_type, dtype=-1, transpose_weight=False)[0]
