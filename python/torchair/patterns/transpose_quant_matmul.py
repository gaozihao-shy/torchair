__all__ = []

import functools
import operator
import sys
import torch

from torch._inductor.pattern_matcher import Match, MultiOutputPattern, CallFunction, KeywordArg, Ignored
from torch._subclasses.fake_tensor import FakeTensorMode

from torchair.core.utils import logger
from torchair.patterns.pattern_pass_manager import _PatternPassManager, _check_pattern_stream


def _pattern_extra_check_stream(match: Match) -> bool:
    if not _check_pattern_stream(match, "Addrmsnormquant"):
        return False

    return True

def get_inputs(with_bias=False):
    """
    generate example inputs for addrmsnormquant fusion
    """
    N, D = 2, 4
    xshape = [N, D]
    type_input = torch.float16 # BFLOAT16、FLOAT16
    gammashape = [D]

    x1 = torch.rand(xshape, dtype=type_input, device="npu") 
    x2 = torch.rand(xshape, dtype=type_input, device="npu")
    gamma = torch.rand(gammashape, dtype=type_input, device="npu") 
    scales = torch.ones(gammashape, dtype=torch.float32, device="npu")  # FLOAT32、BFLOAT16
    zero_points = torch.tensor(gammashape, dtype=torch.int32, device="npu") # INT32、BFLOAT16
    if with_bias:
        biasshape = [N]
        bias = torch.rand(gammashape, dtype=type_input, device="npu") # dtype same with gamma
        return (x1, x2, gamma, scales, zero_points, bias)
    return (x1, x2, gamma, scales, zero_points)

@functools.lru_cache(None)
def _register_addrmsnormquant_pattern(pattern_pass_manager: _PatternPassManager, esp: float):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The addrmsnormquant fusion will only be enabled in a torch npu env.'
                        'When there is no torch_npu in the env, skip fusion.')
        return

    # replace the operator combination of npu_add_rms_norm and npu_quantize 
    # with the npu_add_rms_norm_quant operator. 
    def search_fn(x1, x2, gamma, scales, zero_points):
        y, _, x_out = torch.ops.npu.npu_add_rms_norm.default(x1, x2, gamma, esp)
        y_out = torch.ops.npu.npu_quantize.default(y, scales, zero_points=zero_points, dtype=torch.qint8, axis=-1) 
        return y_out, x_out,
    
    def replace_fn(x1, x2, gamma, scales, zero_points): 
        y1, _, x_out = torch.ops.npu.npu_add_rms_norm_quant.default(x1, x2, gamma, scales, zero_points, axis=-1, epsilon=esp) # 输出类型支持INT8，axis当前仅支持-1，传其他值均不生效
        return y1, x_out
    
    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=get_inputs(),
            extra_check=_pattern_extra_check_stream
        )

@functools.lru_cache(None)
def _register_addrmsnormquant_pattern_bias(pattern_pass_manager: _PatternPassManager, esp: float):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The addrmsnormquant fusion will only be enabled in a torch npu env.'
                        'When there is no torch_npu in the env, skip fusion.')
        return

    # replace the operator combination of npu_add_rms_norm and npu_quantize 
    # with the npu_add_rms_norm_quant operator. 
    def search_fn(x1, x2, gamma, scales, zero_points, bias):
        y, _, x_out = torch.ops.npu.npu_add_rms_norm.default(x1, x2, gamma, esp)
        y += bias
        y_out = torch.ops.npu.npu_quantize.default(y, scales, zero_points=zero_points, dtype=torch.qint8, axis=-1) 
        return y_out, x_out,
    
    def replace_fn(x1, x2, gamma, scales, zero_points, bias): 
        y1, _, x_out = torch.ops.npu.npu_add_rms_norm_quant.default(x1, x2, gamma, scales, zero_points, axis=-1, epsilon=esp, beta=bias) # 输出类型支持INT8，axis当前仅支持-1，传其他值均不生效
        return y1, x_out
    
    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=get_inputs(with_bias=True),
            extra_check=_pattern_extra_check_stream
        )

@functools.lru_cache(None)
def _register_batchmatmultranspose_patterns(pattern_pass_manager: _PatternPassManager):
    _register_addrmsnormquant_pattern(pattern_pass_manager, esp=1e-5)
    _register_addrmsnormquant_pattern(pattern_pass_manager, esp=1e-6)
    _register_addrmsnormquant_pattern_bias(pattern_pass_manager, esp=1e-5)   
    _register_addrmsnormquant_pattern_bias(pattern_pass_manager, esp=1e-6)
    