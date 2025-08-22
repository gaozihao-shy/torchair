from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload, Optional
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, BF16, F64, I32, I16, I64, \
    I8, U8, BOOL, Support
from torchair._ge_concrete_graph.utils import dtype_promote


@register_fx_node_ge_converter(torch.ops.npu.npu_gather_selection_kv_cache_functional.default)
def conveter_npu_gather_selection_kv_cache_functional_default(
    selection_k_rope: Tensor,
    selection_kv_cache: Tensor,
    selection_kv_block_table: Tensor,
    selection_kv_block_status: Tensor,
    selection_topk_indices: Tensor,
    full_k_rope: Tensor,
    full_kv_cache: Tensor,
    full_kv_block_table: Tensor,
    full_kv_actual_seq: Tensor,
    full_q_actual_seq: Tensor,
    *,
    selection_topk_block_size: int = 64):

    selection_k_rope_copy = ge.TensorMove(selection_k_rope)
    selection_kv_cache_copy = ge.TensorMove(selection_kv_cache)
    selection_kv_block_table_copy = ge.TensorMove(selection_kv_block_table)
    selection_kv_block_status_copy = ge.TensorMove(selection_kv_block_status)
    out0, out1, out2, out3, out4 =  ge.GatherSelectionKvCache(selection_k_rope_copy, selection_kv_cache_copy, selection_kv_block_table_copy, selection_kv_block_status_copy,
                                                              selection_topk_indices, full_k_rope, full_kv_cache, full_kv_block_table, full_kv_actual_seq, full_q_actual_seq,
                                                              selection_topk_block_size=selection_topk_block_size)

    return out4, out0, out1, out2, out3