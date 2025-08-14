from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload,
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec, DataType
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, F64, I32, I16, I64, I8, U8, \
    BOOL, Support
from torchair._ge_concrete_graph.utils import dtype_promote

@register_fx_node_ge_converter(torch.ops.npu.npu_nsa_select_attention_infer.default)
def convert_npu_npu_nsa_select_attention_infer(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    topk_indices: Tensor,
    scale_value: float,
    head_num: int,
    key_value_head_num: int,
    select_block_size: int,
    select_block_count: int,
    page_block_size: int,
    *,
    query_rope: Optional[Tensor] = None,
    key_rope: Optional[Tensor] = None,
    layout: str = "BSND",
    sparse_mode: int = 3,
    atten_mask: Optional[Tensor] = None,
    block_table: Optional[Tensor] = None,
    actual_seq_qlen: Optional[List[int]] = None,
    actual_seq_kvlen: Optional[List[int]] = None,
    meta_outputs: TensorSpec = None,
):
    # 禁止单独修改此函数，请同步修改传device tensor的actual seq length接口
    if actual_seq_qlen is not None:
        actual_seq_qlen = dtype_promote(actual_seq_qlen, target_dtype=DataType.DT_INT64)
    if actual_seq_kvlen is not None:
        actual_seq_kvlen = dtype_promote(actual_seq_kvlen, target_dtype=DataType.DT_INT64)

    return ge.NsaSelectAttentionInfer(query, key, value, topk_indices, atten_mask=atten_mask, block_table=block_table,
        actual_q_seq_lengths=actual_seq_qlen, actual_kv_seq_lengths=actual_seq_kvlen,
        query_rope=query_rope, key_rope=key_rope, input_layout=layout, num_heads=head_num,
        num_key_value_heads=key_value_head_num, selected_block_size=select_block_size, selected_block_count=select_block_count,
        block_size=page_block_size, scale_value=scale_value, sparse_mode=sparse_mode)