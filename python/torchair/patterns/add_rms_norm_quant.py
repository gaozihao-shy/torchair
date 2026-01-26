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

def get_inputs():
    data_type = torch.float16
    data_type1 = torch.float32
    data_type2 = torch.int32

    N = 2
    D = 4
    xshape = [N, D]
    gammashape = [D]
    eps = 1e-5
    x1 = torch.rand(xshape).to(data_type).npu() # BFLOAT16、FLOAT16
    x2 = torch.rand(xshape).to(data_type).npu()
    gamma = torch.rand(gammashape).to(data_type).npu() #BFLOAT16、FLOAT16
    scales = torch.tensor(gammashape, dtype=data_type1, device="npu")  # FLOAT32、BFLOAT16
    zero_points = torch.tensor(gammashape, dtype=data_type2, device="npu") # INT32、BFLOAT16
    return (x, x, gamma, scales, zero_points)

@functools.lru_cache(None)
def _register_addrmsnormquant_pattern(pattern_pass_manager: _PatternPassManager, esp: int = ):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The addrmsnormquant fusion will only be enabled in a torch npu env.'
                        'When there is no torch_npu in the env, skip fusion.')
        return

    def search_fn(x1, x2, gamma, scales, zero_points):
        y, _, xOut = torch.ops.npu.npu_add_rms_norm.default(x1, x2, gamma, 1e-5)
        yOut = torch.ops.npu.npu_quantize.default(y, scales, zero_points=zero_points, dtype=torch.qint8, axis=-1) 
        return yOut, xOut,
    
    def replace_fn(x1, x2, gamma, scales, zero_points): 
        y1, _, x_out = torch.ops.npu.npu_add_rms_norm_quant.default(x1, x2, gamma, scales, zero_points, axis=-1, epsilon=1e-5) # 输出类型支持INT8，axis当前仅支持-1，传其他值均不生效
        return y1, x_out
    
    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds


        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=(x1, x2, gamma, scales, zero_points),
            extra_check=_pattern_extra_check_stream
        )



@functools.lru_cache(None)
def _register_batchmatmultranspose_patterns(pattern_pass_manager: _PatternPassManager):
    _register_batchmatmultranspose_pattern(pattern_pass_manager, 0, 1)
    