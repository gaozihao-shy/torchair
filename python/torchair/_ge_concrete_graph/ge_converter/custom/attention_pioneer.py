from typing import List, Optional, Union

import torch
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair._ge_concrete_graph.utils import dtype_promote
from torchair.ge._ge_graph import DataType, Tensor, TensorSpec


@register_fx_node_ge_converter(torch.ops.npu._npu_attention_pioneer.default)
def convert_npu_npu_attention_pioneer(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    atten_mask: Optional[Tensor] = None,
    actual_seq_lengths: Optional[Union[List[int], Tensor]] = None,
    actual_seq_lengths_kv: Optional[Union[List[int], Tensor]] = None,
    block_table: Optional[Tensor] = None,
    query_rope: Optional[Tensor] = None,
    key_rope: Optional[Tensor] = None,
    key_sink: Optional[Tensor] = None,
    key_rope_sink: Optional[Tensor] = None,
    value_sink: Optional[Tensor] = None,
    num_heads: int = 1,
    scale: float = 1.0,
    pre_tokens: int = 2147483647,
    next_tokens: int = 2147483647,
    input_layout: str = "BSH",
    num_key_value_heads: int = 0,
    sparse_mode: int = 0,
    block_size: int = 0,
    softmax_lse_flag: bool = False,
    meta_outputs: TensorSpec = None,
):
    # 禁止单独修改此函数，请同步修改传device tensor的actual seq length接口
    if input_layout == 'BSH' or key.rank == 3 or value.rank == 3:
        const = ge.Const([1, 1, 8])
        if key.rank == 5 or value.rank == 5:
            const = ge.Const([1, 1, 1, 1, 8])
    else:
        const = ge.Const([1, 1, 1, 8])
        if key.rank == 5 or value.rank == 5:
            const = ge.Const([1, 1, 1, 1, 8])
    if key is not None and key.dtype == DataType.DT_INT32:
        shape = ge.Shape(key)
        key_shape = ge.Mul(shape, const)
        key = ge.Bitcast(key, type=DataType.DT_INT4)
        key = ge.Reshape(key, key_shape)

    if value is not None and value.dtype == DataType.DT_INT32:
        shape = ge.Shape(value)
        value_shape = ge.Mul(shape, const)
        value = ge.Bitcast(value, type=DataType.DT_INT4)
        value = ge.Reshape(value, value_shape)

    key_list = [key]
    value_list = [value]
    if actual_seq_lengths is not None:
        actual_seq_lengths = dtype_promote(actual_seq_lengths, target_dtype=DataType.DT_INT64)
    if actual_seq_lengths_kv is not None:
        actual_seq_lengths_kv = dtype_promote(actual_seq_lengths_kv, target_dtype=DataType.DT_INT64)
    return ge.AttentionPioneer(query, key_list, value_list, atten_mask=atten_mask,
        actual_seq_lengths=actual_seq_lengths, actual_seq_lengths_kv=actual_seq_lengths_kv,
        block_table=block_table, query_rope=query_rope, key_rope=key_rope, key_sink=key_sink, key_rope_sink=key_rope_sink, value_sink=value_sink,
        num_heads=num_heads, scale=scale, pre_tokens=pre_tokens, next_tokens=next_tokens, input_layout=input_layout,
        num_key_value_heads=num_key_value_heads, sparse_mode=sparse_mode,
        block_size=block_size, softmax_lse_flag=softmax_lse_flag)