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

import sys
import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter, declare_supported
from torchair.ge._ge_graph import Tensor, TensorSpec, torch_type_to_ge_type
from torchair._ge_concrete_graph.utils import dtype_promote
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, F16, I32, I16, I64, I8, U8, BF16, Support


@declare_supported(
    [
        Support(F32(2, 1, 3), F32(2, 1, 3), I32(2), compress_lens=I32(1), compress_seq_offsets=I32(1), seq_lens=I32(1),
                out=(F32(3, 3, 1, 3), F32(3, 3, 1, 3))),
        Support(F32(2, 1, 3), F32(2, 1, 3), I32(2), out=(F32(3, 3, 1, 3), F32(3, 3, 1, 3))),
        Support(F16(2, 1, 3), F16(2, 1, 3), I32(2), compress_lens=I32(1), compress_seq_offsets=I32(1), seq_lens=I32(1),
                out=(F16(3, 3, 1, 3), F16(3, 3, 1, 3))),
        Support(BF16(2, 1, 3), BF16(2, 1, 3), I32(2), compress_lens=I32(1), compress_seq_offsets=I32(1), seq_lens=I32(1),
                out=(BF16(3, 3, 1, 3), BF16(3, 3, 1, 3))),
        Support(BF16(2, 1, 3), BF16(2, 1, 3), I32(2), out=(BF16(3, 3, 1, 3), BF16(3, 3, 1, 3))),
        Support(I32(6, 1, 1, 128), I32(6, 1, 1, 128), I64(6, 1), compress_lens=I64(6, 1), compress_seq_offsets=I64(6), seq_lens=I64(6),
                out=(I32(32, 128, 1, 128), I32(32, 128, 1, 128))),
        Support(I32(6, 1, 1, 128), I32(6, 1, 1, 128), I32(6, 1), out=(I32(32, 128, 1, 128), I32(32, 128, 1, 128))),
        Support(I16(6, 1, 1, 128), I16(6, 1, 1, 128), I32(6, 1), compress_lens=I32(6, 1), compress_seq_offsets=I32(6), seq_lens=I32(6),
                out=(I16(32, 128, 1, 128), I16(32, 128, 1, 128))),
        Support(U8(6, 1, 1, 128), U8(6, 1, 1, 128), I32(6, 1), compress_lens=I32(6, 1), compress_seq_offsets=I32(6), seq_lens=I32(6),
                out=(U8(32, 128, 1, 128), U8(32, 128, 1, 128))),
        Support(I8(6, 1, 1, 128), I8(6, 1, 1, 128), I32(6, 1), compress_lens=I32(6, 1), compress_seq_offsets=I32(6), seq_lens=I32(6),
                out=(I8(32, 128, 1, 128), I8(32, 128, 1, 128))),
    ]
)

@register_fx_node_ge_converter(torch.ops.npu.npu_scatter_pa_kv_cache_functional.default)
def conveter_npu_scatter_pa_kv_cache_functional(
    key: Tensor,
    value: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    slot_mapping: Tensor,
    *,
    compress_lens: Optional[Tensor] = None,
    compress_seq_offsets: Optional[Tensor] = None,
    seq_lens: Optional[Tensor] = None,
    meta_outputs: TensorSpec = None
):

    '''
    npu_scatter_pa_kv_cache_functional(Tensor key, Tensor value, Tensor key_cache, Tensor value_cache, Tensor slot_mapping, *, Tensor? compress_lens=None, Tensor? compress_seq_offsets=None, Tensor? seq_lens=None, str cache_mode='Norm') -> (Tensor, Tensor)
    '''
    key_cache_copy = ge.TensorMove(key_cache)
    value_cache_copy = ge.TensorMove(value_cache)
    cache_mode = "PA_NZ"
    return ge.ScatterPaKvCache(key,
                               key_cache_copy,
                               slot_mapping,
                               value,
                               value_cache_copy,
                               compress_lens = compress_lens,
                               compress_seq_offset = compress_seq_offsets,
                               seq_lens = seq_lens,
                               cache_mode = cache_mode)