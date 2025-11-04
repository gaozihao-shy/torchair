from torchair._ge_concrete_graph.ge_converter.converter_utils import *



@register_fx_node_ge_converter(torch.ops.npu.npu_lightning_indexer_quant.default)
def convert_npu_lightning_indexer_quant(
    query: Tensor,
    key: Tensor,
    weights: Tensor,
    query_dequant_scale: Tensor,
    key_dequant_scale: Tensor,
    query_quant_mode: int,
    key_quant_mode: int,
    *,
    actual_seq_lengths_query: Optional[Tensor] = None,
    actual_seq_lengths_key: Optional[Tensor] = None,
    block_table: Optional[Tensor] = None,
    layout_query: str = "BSND",
    layout_key: str = "PA_BSND",
    sparse_count: int = 2048,
    sparse_mode: int = 3,
    pre_tokens: int = 9223372036854775807,
    next_tokens: int = 9223372036854775807,
    meta_outputs: TensorSpec = None,
):
    return ge.LightningIndexerQuant(query, key, weights, query_dequant_scale, key_dequant_scale, 
    actual_seq_lengths_query=actual_seq_lengths_query, actual_seq_lengths_key=actual_seq_lengths_key,
    block_table=block_table, query_quant_mode=query_quant_mode, key_quant_mode=key_quant_mode, layout_query=layout_query, 
    layout_key=layout_key, sparse_count=sparse_count, sparse_mode=sparse_mode, pre_tokens=pre_tokens, next_tokens=next_tokens)
