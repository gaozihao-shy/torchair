from typing import (
    Any,
    Optional
)

import torch
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter, \
                                                       torch_type_to_ge_type
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec, DataType
from torchair.ge_concrete_graph.supported_declaration import F32, F16, I8, Support


@declare_supported([
    Support(F16(16, 1, 11264), F16(1, 1, 11264)),
    Support(F32(16, 1, 11264), F32(1, 1, 11264), F32(1, 1, 11264)),
    Support(F32(16, 1, 11264), F32(1, 1, 11264), F32(1, 1, 11264), dst_dtype=torch.int8),
    Support(F32(16, 1, 11264), F32(1, 1, 11264), F32(1, 1, 11264), dst_dtype=torch.float16)
])
@register_fx_node_ge_converter(torch.ops.npu.npu_ascend_quant.default)
def convert_npu_ascend_quant_default(
    x: Tensor,
    scale: Tensor,
    *,
    offset: Optional[Tensor] = None,
    dst_dtype: Optional[int] = None
):
    """NB: npu::npu_ascend_quant(Tensor x, Tensor scale, *, Tensor? offset=None,
                                 ScalarType? dst_dtype=None) -> (Tensor)"""

    dst_type = DataType.DT_INT8
    if dst_dtype is not None:
        if dst_dtype != torch.int8:
            raise NotImplementedError("AscendQuant only support int8 for dst_dtype")
        dst_type = torch_type_to_ge_type(dst_dtype)

    return ge.AscendQuantV2(x, scale, offset, dst_type=dst_type)
