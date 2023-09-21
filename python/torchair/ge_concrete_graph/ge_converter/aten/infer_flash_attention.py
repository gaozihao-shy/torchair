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

@register_fx_node_ge_converter(torch.ops.npu.npu_prompt_flash_attention.default)
def convert_npu_npu_prompt_flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    padding_mask: Optional[Tensor] = None,
    atten_mask: Optional[Tensor] = None,
    actual_seq_lengths: Optional[Union[List[int], Tensor]] = None,
    num_heads: int = 1,
    scale_value: float = 1.0,
    pre_tokens: int = 2147473647,
    next_tokens: int = 0,
    input_layout: str = "BSH",
    num_key_value_heads: int = 0,
    meta_outputs: TensorSpec = None,
):
    """ NB: aten::prompt_flash_attention(Tensor query, Tensor key, Tensor value, int num_heads, str input_layout...) -> Tensor """

    if actual_seq_lengths != None and isinstance(actual_seq_lengths, Tensor):
        raise NotImplementedError("torch.ops.np.PromptFlashAttention is not implemented while actual_seq_lengths is Tensor!")

    return ge.PromptFlashAttention(query, key, value, padding_mask = padding_mask, atten_mask = atten_mask, actual_seq_lengths = actual_seq_lengths,
                                   num_heads=num_heads, scale_value=scale_value, pre_tokens=pre_tokens, next_tokens=next_tokens, input_layout=input_layout, num_key_value_heads=num_key_value_heads)


@register_fx_node_ge_converter(torch.ops.npu.npu_incre_flash_attention.default)
def convert_npu_npu_incre_flash_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    padding_mask: Optional[Tensor] = None,
    atten_mask: Optional[Tensor] = None,
    actual_seq_lengths: Optional[Union[List[int], Tensor]] = None,
    num_heads: int = 1,
    scale_value: float = 1.0,
    input_layout: str = "BSH",
    num_key_value_heads: int = 0,
    meta_outputs: TensorSpec = None,
):
    """ NB: aten::incre_flash_attention(Tensor query, Tensor key, Tensor value, int num_heads, str input_layout...) -> Tensor """
    if actual_seq_lengths != None and isinstance(actual_seq_lengths, Tensor):
        raise NotImplementedError("torch.ops.np.IncreFlashAttention is not implemented while actual_seq_lengths is Tensor!") 
    keyList = [key]
    valueList = [value]
    
    return ge.IncreFlashAttention(query, keyList, valueList, padding_mask=padding_mask, atten_mask=atten_mask, actual_seq_lengths=actual_seq_lengths, num_heads=num_heads,
        scale_value=scale_value, input_layout=input_layout, num_key_value_heads=num_key_value_heads)
