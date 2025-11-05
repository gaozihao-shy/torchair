from torchair._ge_concrete_graph.ge_converter.converter_utils import *



@register_fx_node_ge_converter(torch.ops.npu.npu_sparse_flash_attention_antiquant.default)
def convert_npu_sparse_flash_attention_antiquant(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    sparse_indices: Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    *,
    key_dequant_scale: Optional[Tensor] = None,
    value_dequant_scale: Optional[Tensor] = None,
    block_table: Optional[Tensor] = None,
    actual_seq_lengths_query: Optional[Tensor] = None,
    actual_seq_lengths_kv: Optional[Tensor] = None,
    sparse_block_size: int = 1,
    layout_query: str = "BSND",
    layout_kv: str = "BSND",
    sparse_mode: int = 3,
    pre_tokens: int = 9223372036854775807,
    next_tokens: int = 9223372036854775807,
    attention_mode: int = 2,
    quant_scale_repo_mode: int = 1,
    tile_size: int = 128,
    rope_head_dim: int = 64,
    meta_outputs: TensorSpec = None,
):
    return ge.SparseFlashAttentionAntiquant(query, key, value, sparse_indices, key_dequant_scale=key_dequant_scale,
        value_dequant_scale=value_dequant_scale, block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query, actual_seq_lengths_kv=actual_seq_lengths_kv,
        scale_value=scale_value, key_quant_mode=key_quant_mode, value_quant_mode=value_quant_mode,
        sparse_block_size=sparse_block_size, layout_query=layout_query, layout_kv=layout_kv, sparse_mode=sparse_mode,
        pre_tokens=pre_tokens, next_tokens=next_tokens, attention_mode=attention_mode,
        quant_scale_repo_mode=quant_scale_repo_mode, tile_size=tile_size, rope_head_dim=rope_head_dim)