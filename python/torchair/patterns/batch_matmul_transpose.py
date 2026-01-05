__all__ = []

import functools
import sys
import torch

from torch._inductor.pattern_matcher import Match, CallFunction, KeywordArg, Ignored
from torch._subclasses.fake_tensor import FakeTensorMode

from torchair.core.utils import logger
from torchair.patterns.pattern_pass_manager import _PatternPassManager


def _pattern_extra_check(match: Match) -> bool:
    """
    Checks if all nodes in the same stream.
    Checks whether the K/N size of the npu_transpose_batchmatmul operation is divisible by 128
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
                        f"Cross-stream operation detected in pattern match for npu_transpose_batchmatmul. "
                        f"Multiple streams found: {non_default_streams}. "
                        f"Fusion is not supported for cross-stream operations."
                    )
                    return False
        if node.target == torch.ops.aten.bmm.default:
            kn = 2 # K/N
            for i, arg in enumerate(node.args):
                input_arg = arg.meta.get("val")
                if not isinstance(input_arg, torch.Tensor):
                    return False
                if input_arg.dtype not in [torch.bfloat16, torch.float16, torch.float32]:
                    logger.debug(
                        f"input type detected in pattern match for npu_transpose_batchmatmul."
                        f"input{i} dtype: {input_arg.dtype}. "
                        f"Fusion is not supported because data types not in [torch.bfloat16, torch.float16, torch.float32]."
                    )
                    return False
                if input_arg.shape[kn] % 128 != 0: # the K/N input of the npu_transpose_batchmatmul must be divisible by 128
                    logger.debug(
                        f"input size detected in pattern match for npu_transpose_batchmatmul."
                        f"input{i} size: {input_arg.shape}. "
                        f"Fusion is not supported because the K/N input of the npu_transpose_batchmatmul must be divisible by 128."
                    )
                    return False
        if node.target == torch.ops.aten.view.default:
            input_shape = node.args[0].meta.get("val").shape
            output_shape = node.meta.get("val").shape
            if input_shape != output_shape:
                logger.debug(
                    f"input and output size detected in pattern match for npu_transpose_batchmatmul."
                    f"input size: {input_shape}, output size: {output_shape}. "
                )
                return False

    if has_default and len(non_default_streams) > 0:
        logger.debug(
            f"Cross-stream operation detected in pattern match for npu_transpose_batchmatmul. "
            f"Multiple streams found: {non_default_streams}. "
            f"Fusion is not supported for cross-stream operations."
        )
        return False

    return True


@functools.lru_cache(None)
def _register_batchmatmultranspose_pattern(pattern_pass_manager: _PatternPassManager):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The batchmatmultranspose fusion will only be enabled in a torch npu env.'
                    'When there is no torch_npu in the env, skip fusion.')
        return

    def search_fn(x1, x2):
        pass

    # For scenarios in long-cat networks, replace the operator
    # combination of btachmatmultranspose with the npu_transpose_batchmatmul operator
    def replace_fn(x1, x2):
        output = torch.ops.npu.npu_transpose_batchmatmul.default(x1, x2)
        return output

    def _build_search_pattern():
        """
        The search matching pattern equivalent to the operator combination in search_fn:

        def search_fn(x1, x2):
            y_bmm = torch.ops.aten.bmm.default(x1, x2)
            yOut= torch.ops.aten.transpose.int(y_bmm, 1, 0)
            return yOut
        """
        output = CallFunction(
            torch.ops.aten.transpose.int,
            CallFunction(
                torch.ops.aten.bmm.default,
                KeywordArg("x1"),
                KeywordArg("x2"),
            ),
            Ignored(),
            Ignored()
        )
        return output

    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        input_tensor = functools.partial(torch.empty, (1, 1, 1), device="npu", dtype=torch.float16)
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=(input_tensor(), input_tensor()),
            extra_check=_pattern_extra_check,
            search_fn_pattern=_build_search_pattern()
        )


@functools.lru_cache(None)
def _register_batchmatmultranspose_pattern1(pattern_pass_manager: _PatternPassManager):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The batchmatmultranspose fusion will only be enabled in a torch npu env.'
                    'When there is no torch_npu in the env, skip fusion.')
        return

    def search_fn(x1, x2):
        pass

    # For scenarios in long-cat networks, replace the operator
    # combination of btachmatmultranspose with the npu_transpose_batchmatmul operator
    def replace_fn(x1, x2):
        output = torch.ops.npu.npu_transpose_batchmatmul.default(x1, x2)
        return output

    def _build_search_pattern():
        """
        The search matching pattern equivalent to the operator combination in search_fn:

        def search_fn(x1, x2):
            y_bmm = torch.ops.aten.bmm.default(x1, x2)
            y_shape = torch.ops.aten.reshape.default(y_bmm, y_bmm.size)
            yOut= torch.ops.aten.transpose.int(y_shape, 1, 0)
            return yOut
        """
        bmm_output = CallFunction(
            torch.ops.aten.bmm.default,
            KeywordArg("x1"),
            KeywordArg("x2")
        )

        reshape_output = CallFunction(
            torch.ops.aten.view.default,
            bmm_output,
            Ignored()
        )

        output = CallFunction(
            torch.ops.aten.transpose.int,
            reshape_output,
            Ignored(),
            Ignored()
        )
        return output

    fake_mode = FakeTensorMode()
    with fake_mode:
        # sizes/values don't actually matter for initial trace
        # once we get a possible match we re-trace with the actual values and verify the match still holds
        input_tensor = functools.partial(torch.empty, (1, 1, 1), device="npu", dtype=torch.float16)
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=(input_tensor(), input_tensor()),
            extra_check=_pattern_extra_check,
            search_fn_pattern=_build_search_pattern()
        )