__all__ = []

import functools
import torch

try:
    import torch_npu
except ImportError:
    logger.warning(f'Skip import as can not found torch_npu in current environment')
    pass

from torch._inductor.pattern_matcher import Match
from torch._subclasses.fake_tensor import FakeTensorMode
from torchair.patterns.pattern_pass_manager import _PatternPassManager


def _pattern_extra_check(match: Match) -> bool:
    """
    Checks if all nodes in the same stream.
    """
    non_default_streams = set()
    has_default = False

    for node in match.nodes:
        if node.op == "call_function":
            current_stream = node.meta.get("stream_label")
            if current_stream is None:
                has_default = True
            else:
                non_default_streams.add(current_stream)
                if len(non_default_streams) > 1:
                    logger.debug(
                        f"Cross-stream operation detected in pattern match for Addrmsnormdynamicquant. " 
                        f"Multiple streams found: {non_default_streams}. "
                        f"Fusion is not supported for cross-stream operations."
                    )
                    return False

    if has_default and len(non_default_streams) > 0:
        logger.debug(
            f"Cross-stream operation detected in pattern match for Addrmsnormdynamicquant. " 
            f"Multiple streams found: {non_default_streams}. "
            f"Fusion is not supported for cross-stream operations."
        )
        return False

    return True


@functools.lru_cache(None)
def _register_addrmsnormdynamicquant_pattern(pattern_pass_manager: _PatternPassManager):
    def search_fn(x1, x2, gamma, smooth_scales):
        y, _, xOut = torch_npu.npu_add_rms_norm(x1, x2, gamma)
        yOut, scale1Out = torch_npu.npu_dynamic_quant(y, smooth_scales=smooth_scales)
        return yOut, xOut, scale1Out
    
    def replace_fn(x1, x2, gamma, smooth_scales):
        yOut, _, xOut, scale1Out, _ = torch_npu.npu_add_rms_norm_dynamic_quant(
            x1, x2, gamma,
            smooth_scale1=smooth_scales,
            output_mask=[True, True],
        )
        return yOut, xOut, scale1Out
    
    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        input_tensor = functools.partial(torch.empty, (1, 1, 2), device="npu", dtype=torch.float16)
        kwargs_tensor = functools.partial(torch.empty, 2, device="npu", dtype=torch.float16)
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=(input_tensor(), input_tensor(), kwargs_tensor(), kwargs_tensor()),
            extra_check=_pattern_extra_check
        )


@functools.lru_cache(None)
def _register_addrmsnormdynamicquant_pattern2(pattern_pass_manager: _PatternPassManager):
    def search_fn(x1, x2, gamma):
        y, _, xOut = torch_npu.npu_add_rms_norm(x1, x2, gamma)
        yOut, scale1Out = torch_npu.npu_dynamic_quant(y.flatten(0, 1))
        scale1Out_view = scale1Out.view(-1, 1)
        return yOut, xOut, scale1Out_view
    
    def replace_fn(x1, x2, gamma):
        yOut, _, xOut, scale1Out, _ = torch_npu.npu_add_rms_norm_dynamic_quant(
            x1, x2, gamma,
            output_mask=[True, True],
        )
        yOut_flatten = yOut.flatten(0, 1)
        scale1Out_view = scale1Out.view(-1, 1)
        return yOut_flatten, xOut, scale1Out_view
    
    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        input_tensor = functools.partial(torch.empty, (1, 1, 2), device="npu", dtype=torch.float16)
        kwargs_tensor = functools.partial(torch.empty, 2, device="npu", dtype=torch.float16)
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=(input_tensor(), input_tensor(), kwargs_tensor()),
            extra_check=_pattern_extra_check
        )