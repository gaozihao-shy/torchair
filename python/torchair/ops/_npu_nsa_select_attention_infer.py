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


lib = torch.library.Library("air", "FRAGMENT")
lib.define(
    """
    npu_nsa_select_attention_infer(Tensor query, Tensor key, Tensor value,
    Tensor topk_indices, float scale_value, int head_num, int key_value_head_num,
    int select_block_size, int select_block_count, int page_block_size,
    *, Tensor? query_rope=None, Tensor? key_rope=None, str layout ='BSND',
    int sparse_mode=0, Tensor? atten_mask=None, Tensor? block_table=None,
    Tensor? actual_seq_qlen=None, Tensor? actual_seq_kvlen=None) -> Tensor
    """
)


def _npu_nsa_select_attention_infer(*args, **kwargs):
    return torch.ops.air.npu_nsa_select_attention_infer(*args, **kwargs)


def npu_nsa_select_attention_infer_impl(*args, **kwargs):
    raise NotImplementedError("eager mode of torchair.ops.npu_nsa_select_attention_infer is not supported, " +
                              "use graph mode or torch_npu.npu_nsa_select_attention_infer!")


torch.library.impl(lib, "npu_nsa_select_attention_infer", "CPU")(npu_nsa_select_attention_infer_impl)
torch.library.impl(lib, "npu_nsa_select_attention_infer", "PrivateUse1")(npu_nsa_select_attention_infer_impl)



@register_fx_node_ge_converter(torch.ops.air.npu_nsa_select_attention_infer.default)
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
    actual_seq_qlen: Optional[Tensor] = None,
    actual_seq_kvlen: Optional[Tensor] = None,
    meta_outputs: TensorSpec = None,
):
    # # 禁止单独修改此函数，请同步修改actual seq length为symint list的接口
    # if input_layout == 'BSH':
    #     const = ge.Const([1, 1, 8])
    # else:
    #     const = ge.Const([1, 1, 1, 8])
    # if key is not None and key.dtype == DataType.DT_INT32:
    #     shape = ge.Shape(key)
    #     key_shape = ge.Mul(shape, const)
    #     key = ge.Bitcast(key, type=DataType.DT_INT4)
    #     key = ge.Reshape(key, key_shape)

    # if key_shared_prefix is not None and key_shared_prefix.dtype == DataType.DT_INT32:
    #     shape = ge.Shape(key_shared_prefix)
    #     key_shared_prefix_shape = ge.Mul(shape, const)
    #     key_shared_prefix = ge.Bitcast(key_shared_prefix, type=DataType.DT_INT4)
    #     key_shared_prefix = ge.Reshape(key_shared_prefix, key_shared_prefix_shape)

    # if value is not None and value.dtype == DataType.DT_INT32:
    #     shape = ge.Shape(value)
    #     value_shape = ge.Mul(shape, const)
    #     value = ge.Bitcast(value, type=DataType.DT_INT4)
    #     value = ge.Reshape(value, value_shape)

    # if value_shared_prefix is not None and value_shared_prefix.dtype == DataType.DT_INT32:
    #     shape = ge.Shape(value_shared_prefix)
    #     value_shared_prefix_shape = ge.Mul(shape, const)
    #     value_shared_prefix = ge.Bitcast(value_shared_prefix, type=DataType.DT_INT4)
    #     value_shared_prefix = ge.Reshape(value_shared_prefix, value_shared_prefix_shape)

    # key_list = [key]
    # value_list = [value]
    # dequant_scale_query = None
    # query_quant_mode = 0
    return ge.NsaSelectAttentionInfer(query, key, value, topk_indices, atten_mask=atten_mask, block_table=block_table,
        actual_q_seq_lengths=actual_seq_qlen, actual_kv_seq_lengths=actual_seq_kvlen,
        query_rope=query_rope, key_rope=key_rope, input_layout=layout, num_heads=head_num,
        num_key_value_heads=key_value_head_num, selected_block_size=select_block_size, selected_block_count=select_block_count,
        block_size=page_block_size, scale_value=scale_value, sparse_mode=sparse_mode)


@torch.library.impl(lib, "npu_nsa_select_attention_infer", "Meta")
def npu_nsa_select_attention_infer_meta_impl(query, key, value, topk_indices, scale_value, head_num, key_value_head_num, select_block_size, select_block_count,
                                          page_block_size, *, query_rope=None, key_rope=None, layout='BSND', sparse_mode=0, atten_mask=None, block_table = None, actual_seq_qlen=None, actual_seq_kvlen=None):
    if layout == "TND":
        key_head_dim = value.size(2) / key_value_head_num
        out = torch.empty([query.size(0), query.size(1), head_num * key_head_dim], dtype=query.dtype, device='meta')
    if layout == "BSND":
        out = torch.empty([query.size(0), query.size(1), query.size(2), query.size(3)], dtype=query.dtype,device='meta')
    return out