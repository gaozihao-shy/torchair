from typing import List, Optional
import torch
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec, DataType
from torchair.ge_concrete_graph.supported_declaration import F16, BF16, Support

@declare_supported([
    Support(F16(64, 16384, 16384)),
    Support(BF16(64, 16384, 16384)),
])
@register_fx_node_ge_converter(torch.ops.npu.npu_dynamic_quant.default)
def conveter_npu_dynamic_quant_default(
    input_data: Tensor,
    smooth_scales: Optional[Tensor] = None,
    group_index: Optional[Tensor] = None,
    meta_outputs: List[TensorSpec] = None
):
    # 当前仅支持对称、INT8
    is_symmetrical = True
    dst_type = DataType.DT_INT8
    if group_index is None:
        return ge.DynamicQuant(input_data, smooth_scales)
    return ge.DynamicQuant(input_data, smooth_scales, group_index, is_symmetrical, dst_type)