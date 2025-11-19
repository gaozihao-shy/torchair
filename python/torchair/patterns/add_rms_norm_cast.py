__all__ = []

import functools
import torch

try:
    import torch_npu
except ImportError:
    pass

from torch._inductor.pattern_matcher import Match
from torch._subclasses.fake_tensor import FakeTensorMode
from torchair.patterns.pattern_pass_manager import _PatternPassManager

pattern_pass_manager = _PatternPassManager()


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
                    return False

    if has_default and len(non_default_streams) > 0:
        return False

    return True


@functools.lru_cache(None)
def _register_addrmsnormcast_pattern():
    def search_fn(x1, x2, gamma):
        y, _, xOut = torch_npu.npu_add_rms_norm(x1, x2, gamma)
        h = y.size(-1)
        y_cast = y.view(-1, h).to(torch.float32)
        return y, xOut, y_cast
    
    def replace_fn(x1, x2, gamma):
        y_cast, y, _, xOut = torch_npu.npu_add_rms_norm_cast(
            x1, x2, gamma
        )
        h = y.size(-1)
        y_cast1 = y_cast.view(-1, h)
        return y, xOut, y_cast1
    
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