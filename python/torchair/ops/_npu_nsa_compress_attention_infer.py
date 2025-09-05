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
    npu_nsa_compress_attention_infer(Tensor query, Tensor key, Tensor value, float scale_value, int head_num, \
    int key_value_head_num, int select_block_size, int select_block_count, int page_block_size, int compress_block_size, \
    int compress_stride, *, Tensor? query_rope=None, Tensor? key_rope=None, str layout='TND', int sparse_mode=0, \
    Tensor? atten_mask=None, Tensor? block_table=None, Tensor? topk_mask=None, Tensor? actual_seq_qlen=None, \
    Tensor? actual_cmp_seq_kvlen=None, Tensor? actual_sel_seq_kvlen=None) -> (Tensor, Tensor)
    """
)

def _npu_nsa_compress_attention_infer(*args, **kwargs):
    return torch.ops.air.npu_nsa_compress_attention_infer(*args, **kwargs)


def npu_nsa_compress_attention_infer_impl(*args, **kwargs):
    raise NotImplementedError("eager mode of torchair.ops.npu_nsa_compress_attention_infer is not supported, " +
                              "use graph mode or torch_npu.npu_nsa_compress_attention_infer!")


torch.library.impl(lib, "npu_nsa_compress_attention_infer", "CPU")(npu_nsa_compress_attention_infer_impl)
torch.library.impl(lib, "npu_nsa_compress_attention_infer", "PrivateUse1")(npu_nsa_compress_attention_infer_impl)

@register_fx_node_ge_converter(torch.ops.air.npu_nsa_compress_attention_infer.default)
def convert_npu_npu_nsa_compress_attention_infer(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale_value: float,
    head_num: int,
    key_value_head_num: int,
    select_block_size: int,
    select_block_count: int,
    page_block_size: int,
    compress_block_size: int,
    compress_stride: int,
    *,
    query_rope: Optional[Tensor] = None,
    key_rope: Optional[Tensor] = None,
    layout: str = "BSND",
    sparse_mode: int = 3,
    atten_mask: Optional[Tensor] = None,
    block_table: Optional[Tensor] = None,
    topk_mask: Optional[Tensor] = None,
    actual_seq_qlen: Optional[Tensor] = None,
    actual_cmp_seq_kvlen: Optional[Tensor] = None,
    actual_sel_seq_kvlen: Optional[Tensor] = None,
    meta_outputs: TensorSpec = None,
):

    return ge.NsaCompressAttentionInfer(query, key, value, attentionMaskOptional=atten_mask, blockTableOptional=block_table,
        actualQSeqLenOptional=actual_seq_qlen, actualCmpKvSeqLenOptional=actual_cmp_seq_kvlen,
        actualSelKvSeqLenOptional=actual_sel_seq_kvlen, topkMaskOptional=topk_mask, queryRopeOptional=query_rope,
        keyRopeOptional=key_rope, numHeads=head_num, numKeyValueHeads=key_value_head_num,
        selectBlockSize=select_block_size, selectBlockCount=select_block_count, compressBlockSize=compress_block_size,
        compressStride=compress_stride, scaleValue=scale_value,
        layoutOptional=layout, pageBlockSize=page_block_size,
        sparseMode=sparse_mode)

@torch.library.impl(lib, "npu_nsa_compress_attention_infer","Meta")
def npu_nsa_compress_attention_infer_meta_impl(query,  key, value, scale_value, head_num, key_value_head_num, select_block_size, select_block_count, page_block_size,
                                           compress_block_size, compress_stride, *, query_rope=None, key_rope=None, layout='TND', sparse_mode=0, atten_mask=None, block_table=None, topk_mask=None, actual_seq_qlen=None,
                                           actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None):
    if layout == "TND":
        out = torch.empty([query.size(0), query.size(1), value.size(2) / key_value_head_num], dtype=query.dtype, device='meta')
        topk_indices_out = torch.empty([query.size(0), key_value_head_num, select_block_count], dtype=torch.int32, device='meta')
    if layout == "BSND":
        out = torch.empty([query.size(0), query.size(1), query.size(2), query.size(3)], dtype=query.dtype, device='meta')
        topk_indices_out = torch.empty([query.size(0), query.size(1), key_value_head_num, select_block_count], dtype=torch.int32, device='meta')
    return (out, topk_indices_out)