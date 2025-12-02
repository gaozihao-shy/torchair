from torchair._ge_concrete_graph.ge_converter.converter_utils import *


@register_fx_node_ge_converter(torch.ops.npu.npu_attention_update.default)
def conveter_aten_attention_update_default(
        lse: List[Tensor],
        localOut: List[Tensor],
        updateType: int = 0,
        meta_outputs: TensorSpec = None):
    """
    NB: func: npu_attention_update(List[Tensor], List[Tensor], int updateType=0) -> (Tensor, Tensor)
    """
    return ge.AttentionUpdate(lse, localOut, updateType=updateType)