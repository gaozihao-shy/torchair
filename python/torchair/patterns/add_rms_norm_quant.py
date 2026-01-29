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

    for node in match.nodes:
        if node.target == torch.ops.npu.npu_quantize.default:
            # output dtype only supports INT8
            if node.args[2].meta['val'].dtype in [torch.uint8, torch.int8]:
                return False

        elif node.target == torch.ops.npu.npu_add_rms_norm.default:
            # div_mode=True only supports BFLOAT16 and FLOAT16
            dtype_x0 = node.args[0].meta['val'].dtype
            dtype_x1 = node.args[1].meta['val'].dtype
            if not ((dtype_x0 == torch.float16 and dtype_x1 == torch.float16) or
                    (dtype_x0 == torch.bfloat16 and dtype_x1 == torch.bfloat16)):
                return False
            
            # div_mode=False not supports FLOAT16
            if not node.args[5] and not (dtype_x0 == torch.bfloat16 and dtype_x1 == torch.bfloat16):
                return False

    return True


def _get_inputs(with_bias=False):
    """
    generate example inputs for addrmsnormquant fusion
    """
    N, D = 2, 4
    xshape = [N, D]
    type_input = torch.float16  # BFLOAT16、FLOAT16
    gammashape = [D]

    x1 = torch.rand(xshape, dtype=type_input)
    x2 = torch.rand(xshape, dtype=type_input)
    gamma = torch.rand(gammashape, dtype=type_input)
    scales = torch.ones(gammashape, dtype=torch.float32)  # FLOAT32、BFLOAT16
    zero_points = torch.tensor(gammashape, dtype=torch.int32)  # INT32、BFLOAT16
    if with_bias:
        bias = torch.rand(gammashape, dtype=type_input)  # dtype same with gamma
        return (x1, x2, gamma, scales, zero_points, bias)
    return (x1, x2, gamma, scales, zero_points)


@functools.lru_cache(None)
def _register_addrmsnormquant_pattern(pattern_pass_manager: _PatternPassManager, esp: float, div_mode: bool = True):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The addrmsnormquant fusion will only be enabled in a torch npu env.'
                    'When there is no torch_npu in the env, skip fusion.')
        return

    # replace the operator combination of npu_add_rms_norm and npu_quantize 
    # with the npu_add_rms_norm_quant operator. 
    def search_fn(x1, x2, gamma, scales, zero_points):
        y, _, x_out = torch.ops.npu.npu_add_rms_norm.default(x1, x2, gamma, esp)
        y_out = torch.ops.npu.npu_quantize.default(y, scales, zero_points=zero_points, dtype=torch.qint8, axis=-1, div_mode=div_mode)
        return y_out, x_out,

    def replace_fn(x1, x2, gamma, scales, zero_points):
        # output dtype only supports INT8, axis currently only supports -1, passing other values will not take effect
        y1, _, x_out = torch.ops.npu.npu_add_rms_norm_quant.default(x1, x2, gamma, scales, zero_points, axis=-1, epsilon=esp)
        return y1, x_out

    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=_get_inputs(),
            extra_check=_pattern_extra_check_stream
        )


@functools.lru_cache(None)
def _register_addrmsnormquant_pattern_add(pattern_pass_manager: _PatternPassManager, esp: float, div_mode: bool = True):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The addrmsnormquant fusion will only be enabled in a torch npu env.'
                    'When there is no torch_npu in the env, skip fusion.')
        return

    # replace the operator combination of npu_add_rms_norm and npu_quantize 
    # with the npu_add_rms_norm_quant operator. 
    def search_fn(x1, x2, gamma, scales, zero_points, bias):
        y, _, x_out = torch.ops.npu.npu_add_rms_norm.default(x1, x2, gamma, esp)
        y = y + bias
        y_out = torch.ops.npu.npu_quantize.default(y, scales, zero_points=zero_points, dtype=torch.qint8, axis=-1, div_mode=div_mode)
        return y_out, x_out,

    def replace_fn(x1, x2, gamma, scales, zero_points, bias):
        # output dtype only supports INT8, axis currently only supports -1, passing other values will not take effect
        y1, _, x_out = torch.ops.npu.npu_add_rms_norm_quant.default(x1, x2, gamma, scales, zero_points, axis=-1, epsilon=esp, beta=bias)
        return y1, x_out

    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=_get_inputs(with_bias=True),
            extra_check=_pattern_extra_check_stream
        )


@functools.lru_cache(None)
def _register_addrmsnormquant_pattern_sub(pattern_pass_manager: _PatternPassManager, esp: float, div_mode: bool = True):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The addrmsnormquant fusion will only be enabled in a torch npu env.'
                    'When there is no torch_npu in the env, skip fusion.')
        return

    # replace the operator combination of npu_add_rms_norm and npu_quantize 
    # with the npu_add_rms_norm_quant operator. 
    def search_fn(x1, x2, gamma, scales, zero_points, bias):
        y, _, x_out = torch.ops.npu.npu_add_rms_norm.default(x1, x2, gamma, esp)
        y = y - bias
        y_out = torch.ops.npu.npu_quantize.default(y, scales, zero_points=zero_points, dtype=torch.qint8, axis=-1, div_mode=div_mode)
        return y_out, x_out,

    def replace_fn(x1, x2, gamma, scales, zero_points, bias):
        # output dtype only supports INT8, axis currently only supports -1, passing other values will not take effect
        y1, _, x_out = torch.ops.npu.npu_add_rms_norm_quant.default(x1, x2, gamma, scales, zero_points, axis=-1, epsilon=esp, beta=-bias)
        return y1, x_out

    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=_get_inputs(with_bias=True),
            extra_check=_pattern_extra_check_stream
        )


@functools.lru_cache(None)
def _register_addrmsnormquant_patterns(pattern_pass_manager: _PatternPassManager):
    para = [(1e-5, True), (1e-6, True), (1e-5, False), (1e-6, False)]
    for esp, div_mode in para:
        _register_addrmsnormquant_pattern(pattern_pass_manager, esp=esp, div_mode=div_mode)
        _register_addrmsnormquant_pattern_add(pattern_pass_manager, esp=esp, div_mode=div_mode)
        _register_addrmsnormquant_pattern_sub(pattern_pass_manager, esp=esp, div_mode=div_mode)
