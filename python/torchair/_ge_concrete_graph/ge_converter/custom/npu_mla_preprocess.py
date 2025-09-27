from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload,
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter, \
    torch_type_to_ge_type
from torchair.ge._ge_graph import Tensor, TensorSpec, DataType
from torchair._ge_concrete_graph.supported_declaration import _TypedTensor, F32, \
    F16, F64, I32, I16, I64, I8, U8, BOOL, BF16, Support


@register_fx_node_ge_converter(torch.ops.npu.npu_mla_process.default)
def convert_mpu_mla_preprocess(
        input: Tensor,
        gamma_0: Tensor,
        beta_0: Tensor,
        wdqkv: Tensor,
        descale_0: Tensor,
        gamma_1: Tensor,
        beta_1: Tensor,
        wuq: Tensor,
        descale_1: Tensor,
        gamma_2: Tensor,
        cos: Tensor,
        sin: Tensor,
        wuk: Tensor,
        kv_cache: Tensor,
        kv_cache_rope: Tensor,
        slot_mapping: Tensor,
        *,
        ctkv_scale: Optional[Tensor] = None,
        q_nope_scale: Optional[Tensor] = None,
        quant_scale0: Optional[Tensor] = None,
        quant_offset0: Optional[Tensor] = None,
        quant_scale1: Optional[Tensor] = None,
        quant_offset1: Optional[Tensor] = None,
        bias0: Optional[Tensor] = None,
        bias1: Optional[Tensor] = None,
        q_out0: Optional[Tensor] = None,
        kv_cache0: Optional[Tensor] = None,
        q_out1: Optional[Tensor] = None,
        kv_cache_rope0: Optional[Tensor] = None,
        wdq_dim: int=128,
        q_rope_dim: int=64,
        k_rope_dim: int=64,
        epsilon: float=1e-05,
        q_rotary_coeff: int=2,
        k_rotary_coeff: int=2,
        transepose_wdq: bool=True,
        transepose_wuq: bool=True,
        transepose_wuk: bool=True,
        cache_mode_opt: str="krope_ctkv",
        quant_mode_opt: str="per_tensor_quant_asymm",
        do_rms_norm: bool=True,
        wdkv_split_count: int=1,
        meta_outputs: Any = None):
    cache_mode_i = 1
    if cache_mode_opt == "int8_nzcache":
        cache_mode_i = 2
    elif cache_mode_opt == "nzcache":
        cache_mode_i = 3

    quant_mode_i = 0
    if quant_mode_opt == "per_token_quant_symm":
        quant_mode_i = 1
    elif quant_mode_opt == "per_token_quant_asymm":
        quant_mode_i = 2
    elif quant_mode_opt == "no_quant":
        quant_mode_i = 3

    if ctkv_scale is None:
        ctkv_scale = ge.Fill(1, ge.Cast(1, dst_type=input.dtype))
    if q_nope_scale is None:
        q_nope_scale = ge.Fill(1, ge.Cast(1, dst_type=input.dtype))

    # kv_cache = ge.TensorMove(kv_cache)
    # kv_cache_rope = ge.TensorMove(kv_cache_rope)
    return  ge.MlaPreprocess(input, gamma_0, beta_0, quant_scale0, quant_offset0, wdqkv, descale_0, bias0, gamma_1, beta_1, quant_scale1, quant_offset1, wuq, descale_1, bias1, gamma_2, cos, sin,
               wuk, kv_cache, kv_cache_rope, slot_mapping, ctkv_scale, q_nope_scale, wdq_dim=wdq_dim, q_rope_dim=q_rope_dim, k_rope_dim=k_rope_dim, epsilon=epsilon, q_rotary_coeff=q_rotary_coeff, k_rotary_coeff=k_rotary_coeff, transepose_wdq=transepose_wdq, transepose_wuq=transepose_wuq, transepose_wuk=transepose_wuk, cache_mode=cache_mode_i, quant_mode=quant_mode_i, do_rms_norm=do_rms_norm, wdkv_split_count=wdkv_split_count)