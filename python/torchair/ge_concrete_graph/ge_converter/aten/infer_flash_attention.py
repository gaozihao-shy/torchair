from typing import (
    Any,
    Callable,
    ContextManager,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    overload,
)

import torch
from torch import Generator, contiguous_format, inf, strided
from torch.types import Device, Number, SymInt, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec

@register_fx_node_ge_converter(torch.ops.aten.prompt_flash_attention.default)
def convert_aten_npu_prompt_flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    num_heads: int,
    input_layout: str,
    padding_mask: Optional[Tensor] = None,
    atten_mask: Optional[Tensor] = None,
    actual_seq_lengths: Optional[Union[List[int], Tensor]] = None,
    scale_value: Optional[float] = 1.0,
    pre_tokens: Optional[int] = 214747647,
    next_tokens: Optional[int] = 0,
):
    """ NB: aten::prompt_flash_attention(Tensor query, Tensor key, Tensor value, int num_heads, str input_layout...) -> Tensor """
    if actual_seq_lengths != None and isinstance(actual_seq_lengths, Tensor):
        raise NotImplementedError("torch.ops.aten.PromptFlashAttention is not implemented while actual_seq_lengths is Tensor!")
    
    return ge.PromptFlashAttention(query, key, value, padding_mask, atten_mask, actual_seq_lengths,
                                   num_heads, scale_value, pre_tokens, next_tokens, input_layout)


@register_fx_node_ge_converter(torch.ops.aten.incre_flash_attention.default)
def convert_aten_npu_incre_flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    num_heads: int,
    input_layout: str,
    padding_mask: Optional[Tensor] = None,
    atten_mask: Optional[Tensor] = None,
    actual_seq_lengths: Optional[Union[List[int], Tensor]] = None,
    scale_value: Optional[float] = 1.0,
):
    """ NB: aten::incre_flash_attention(Tensor query, Tensor key, Tensor value, int num_heads, str input_layout...) -> Tensor """
    if actual_seq_lengths != None and isinstance(actual_seq_lengths, Tensor):
        raise NotImplementedError("torch.ops.aten.IncreFlashAttention is not implemented while actual_seq_lengths is Tensor!") 
    
    return ge.IncreFlashAttention(query, key, value, padding_mask, atten_mask, actual_seq_lengths,
                                  num_heads, scale_value, input_layout)