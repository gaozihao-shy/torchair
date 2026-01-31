"""
Pattern matching for npu_transpose_batchmatmul operator fusion.

This module implements pattern matching rules to fuse bmm + transpose operator
combinations into the npu_transpose_batchmatmul operator for better performance.

Supported patterns:
    - pattern:  bmm(x1, x2) -> transpose                              (perm_x1=[0,1,2])
    - pattern1: bmm(x1, x2) -> view -> transpose                      (perm_x1=[0,1,2])
    - pattern2: transpose(x1) -> expand -> view -> bmm -> view -> transpose  (perm_x1=[1,0,2])
    - pattern3: transpose(x1) -> expand -> bmm -> transpose           (perm_x1=[1,0,2])
"""

__all__ = []

import functools
import sys

import torch
from torch._inductor.pattern_matcher import Match, CallFunction, KeywordArg, Ignored
from torch._subclasses.fake_tensor import FakeTensorMode

from torchair.core.utils import logger
from torchair.patterns.pattern_pass_manager import _PatternPassManager, _check_pattern_stream


# Permutation configurations (used by pattern registration)
_PERM_X1_NO_TRANSPOSE = [0, 1, 2]
_PERM_X1_WITH_TRANSPOSE = [1, 0, 2]


def _pattern_extra_check(match: Match) -> bool:
    """
    Perform additional checks on the matched pattern.
    
    This function validates:
    1. All nodes are in the same stream
    2. K*B or K constraint based on perm_x1 configuration
    3. Input tensor dtype and K/N alignment
    4. View/Expand node input/output meta consistency (must be no-op)
    5. Transpose dimension arguments
    
    Args:
        match: The pattern match object.
    
    Returns:
        True if all checks pass, False otherwise.
    """
    from torch._inductor.fx_passes.post_grad import same_meta

    # Constants
    SUPPORTED_DTYPES = [torch.bfloat16, torch.float16, torch.float32]
    KN_ALIGNMENT = 128
    MAX_KB_VALUE = 65536

    def _check_input_tensor(node: torch.fx.Node) -> bool:
        """Check if all input tensors of the bmm node meet the requirements."""
        kn_dim = 2  # K/N is the last dimension for 3D tensors
        for i, arg in enumerate(node.args):
            input_arg = arg.meta.get("val")
            if not isinstance(input_arg, torch.Tensor):
                return False

            # Check dtype
            if input_arg.dtype not in SUPPORTED_DTYPES:
                logger.debug(
                    f"Input type check failed for npu_transpose_batchmatmul. "
                    f"input{i} dtype: {input_arg.dtype}. "
                    f"Fusion is not supported because data types not in {SUPPORTED_DTYPES}."
                )
                return False

            # Check K/N alignment
            if input_arg.shape[kn_dim] % KN_ALIGNMENT != 0:
                logger.debug(
                    f"K/N alignment check failed for npu_transpose_batchmatmul. "
                    f"input{i} size: {input_arg.shape}. "
                    f"Fusion is not supported because K/N must be divisible by {KN_ALIGNMENT}."
                )
                return False

        return True

    def _check_kb_constraint() -> bool:
        """
        Check the K*B constraint based on perm_x1 configuration.
        
        - When perm_x1=[1, 0, 2] (input transpose), K*B must be in range [1, 65536)
        - When perm_x1=[0, 1, 2] (no input transpose), K must be less than 65536
        """
        # Count transpose nodes to determine pattern type
        transpose_count = sum(
            1 for node in match.nodes 
            if node.target == torch.ops.aten.transpose.int
        )
        is_input_x1_transpose = transpose_count >= 2

        # Find the bmm node
        bmm_node = None
        for node in match.nodes:
            if node.target == torch.ops.aten.bmm.default:
                bmm_node = node
                break

        if bmm_node is None:
            logger.debug(
                "BMM node not found in pattern match for npu_transpose_batchmatmul. "
                "Fusion is not supported."
            )
            return False

        # Get the first input tensor (x1) shape: (B, M, K)
        x1_arg = bmm_node.args[0].meta.get("val")
        if x1_arg is None or not isinstance(x1_arg, torch.Tensor):
            logger.debug(
                "Invalid x1 input for BMM node in pattern match for npu_transpose_batchmatmul. "
                f"x1_arg type: {type(x1_arg)}. Fusion is not supported."
            )
            return False

        B, K = x1_arg.shape[0], x1_arg.shape[2]

        if is_input_x1_transpose:
            # perm_x1=[1, 0, 2] case: K*B must be in range [1, 65536)
            kb_product = K * B
            if kb_product < 1 or kb_product >= MAX_KB_VALUE:
                logger.debug(
                    f"K*B constraint check failed for npu_transpose_batchmatmul. "
                    f"K={K}, B={B}, K*B={kb_product}. "
                    f"Fusion is not supported because K*B must be in range [1, {MAX_KB_VALUE}) "
                    f"when perm_x1={_PERM_X1_WITH_TRANSPOSE}."
                )
                return False
        else:
            # perm_x1=[0, 1, 2] case: K must be less than 65536
            if K >= MAX_KB_VALUE:
                logger.debug(
                    f"K constraint check failed for npu_transpose_batchmatmul. "
                    f"K={K}. "
                    f"Fusion is not supported because K must be less than {MAX_KB_VALUE} "
                    f"when perm_x1={_PERM_X1_NO_TRANSPOSE}."
                )
                return False

        return True

    def _check_noop_input_output_meta(node: torch.fx.Node) -> bool:
        """Check if view/expand node's input and output have the same meta (must be no-op)."""
        input_node = node.args[0]
        output_node = node
        if not same_meta(input_node, output_node):
            op_name = node.target.__name__ if hasattr(node.target, '__name__') else str(node.target)
            logger.debug(
                f"{op_name} node input/output meta mismatch for npu_transpose_batchmatmul. "
                f"Fusion is not supported because {op_name} must be a no-op."
            )
            return False
        return True

    def _check_transpose_args(node: torch.fx.Node) -> bool:
        """Check if the transpose node's dimension arguments are valid (only 0 or 1)."""
        dim1, dim2 = node.args[1], node.args[2]
        if dim1 > 1 or dim2 > 1:
            logger.debug(
                f"Transpose args only support 0/1 for npu_transpose_batchmatmul. "
                f"Got dim1={dim1}, dim2={dim2}."
            )
            return False
        return True

    # Check stream consistency
    if not _check_pattern_stream(match, "npu_transpose_batchmatmul"):
        return False

    # Check K*B constraint
    if not _check_kb_constraint():
        return False

    # Check individual nodes
    for node in match.nodes:
        if node.target == torch.ops.aten.bmm.default:
            if not _check_input_tensor(node):
                return False

        if node.target in (torch.ops.aten.view.default, torch.ops.aten.expand.default):
            if not _check_noop_input_output_meta(node):
                return False

        if node.target == torch.ops.aten.transpose.int:
            if not _check_transpose_args(node):
                return False

    return True


def _register_pattern_for_bmm_transpose(
    pattern_pass_manager: _PatternPassManager,
    build_search_pattern,
    input_x1: bool = False
):
    """
    Register a pattern for bmm + transpose fusion.
    
    Args:
        pattern_pass_manager: The pattern pass manager to register with.
        build_search_pattern: A callable that builds the search pattern.
        input_x1: If True, use perm_x1=[1, 0, 2]; otherwise use [0, 1, 2].
    """
    if 'torch_npu' not in sys.modules:
        logger.info(
            'The batchmatmultranspose fusion will only be enabled in a torch npu env. '
            'When there is no torch_npu in the env, skip fusion.'
        )
        return

    def search_fn(x1, x2):
        pass

    perm_x1 = _PERM_X1_WITH_TRANSPOSE if input_x1 else _PERM_X1_NO_TRANSPOSE

    def replace_fn(x1, x2):
        return torch.ops.npu.npu_transpose_batchmatmul.default(x1, x2, perm_x1=perm_x1)

    fake_mode = FakeTensorMode()
    with fake_mode:
        input_tensor = functools.partial(
            torch.empty, (1, 1, 1), device="npu", dtype=torch.float16
        )
        pattern_pass_manager.register_pattern(
            search_fn=search_fn,
            replace_fn=replace_fn,
            example_inputs=(input_tensor(), input_tensor()),
            extra_check=_pattern_extra_check,
            search_fn_pattern=build_search_pattern()
        )


@functools.lru_cache(None)
def _register_batchmatmultranspose_pattern(pattern_pass_manager: _PatternPassManager):
    """
    Register pattern: bmm(x1, x2) -> transpose
    """
    def _build_search_pattern():
        return CallFunction(
            torch.ops.aten.transpose.int,
            CallFunction(
                torch.ops.aten.bmm.default,
                KeywordArg("x1"),
                KeywordArg("x2"),
            ),
            Ignored(),
            Ignored()
        )

    _register_pattern_for_bmm_transpose(pattern_pass_manager, _build_search_pattern)


@functools.lru_cache(None)
def _register_batchmatmultranspose_pattern1(pattern_pass_manager: _PatternPassManager):
    """
    Register pattern: bmm(x1, x2) -> view -> transpose
    """
    def _build_search_pattern():
        bmm_output = CallFunction(
            torch.ops.aten.bmm.default,
            KeywordArg("x1"),
            KeywordArg("x2")
        )
        view_output = CallFunction(
            torch.ops.aten.view.default,
            bmm_output,
            Ignored()
        )
        return CallFunction(
            torch.ops.aten.transpose.int,
            view_output,
            Ignored(),
            Ignored()
        )

    _register_pattern_for_bmm_transpose(pattern_pass_manager, _build_search_pattern)


@functools.lru_cache(None)
def _register_batchmatmultranspose_pattern2(pattern_pass_manager: _PatternPassManager):
    """
    Register pattern: transpose(x1) -> expand -> view -> bmm -> view -> transpose
    """
    def _build_search_pattern():
        transpose_output = CallFunction(
            torch.ops.aten.transpose.int,
            KeywordArg("x1"),
            Ignored(),
            Ignored()
        )
        expand_output = CallFunction(
            torch.ops.aten.expand.default,
            transpose_output,
            Ignored()
        )
        view_output = CallFunction(
            torch.ops.aten.view.default,
            expand_output,
            Ignored()
        )
        bmm_output = CallFunction(
            torch.ops.aten.bmm.default,
            view_output,
            KeywordArg("x2")
        )
        view_output2 = CallFunction(
            torch.ops.aten.view.default,
            bmm_output,
            Ignored()
        )
        return CallFunction(
            torch.ops.aten.transpose.int,
            view_output2,
            Ignored(),
            Ignored()
        )

    _register_pattern_for_bmm_transpose(
        pattern_pass_manager, _build_search_pattern, input_x1=True
    )


@functools.lru_cache(None)
def _register_batchmatmultranspose_pattern3(pattern_pass_manager: _PatternPassManager):
    """
    Register pattern: transpose(x1) -> expand -> bmm -> transpose
    """
    def _build_search_pattern():
        transpose_output = CallFunction(
            torch.ops.aten.transpose.int,
            KeywordArg("x1"),
            Ignored(),
            Ignored()
        )
        expand_output = CallFunction(
            torch.ops.aten.expand.default,
            transpose_output,
            Ignored()
        )
        bmm_output = CallFunction(
            torch.ops.aten.bmm.default,
            expand_output,
            KeywordArg("x2")
        )
        return CallFunction(
            torch.ops.aten.transpose.int,
            bmm_output,
            Ignored(),
            Ignored()
        )

    _register_pattern_for_bmm_transpose(
        pattern_pass_manager, _build_search_pattern, input_x1=True
    )


def _register_batchmatmultranspose_patterns(pattern_pass_manager: _PatternPassManager):
    """
    Register all batchmatmul + transpose fusion patterns.
    
    Patterns are registered in a specific order to ensure proper matching priority.
    More specific patterns (pattern2, pattern3) are registered first.
    """
    _register_batchmatmultranspose_pattern2(pattern_pass_manager)
    _register_batchmatmultranspose_pattern3(pattern_pass_manager)
    _register_batchmatmultranspose_pattern(pattern_pass_manager)
    _register_batchmatmultranspose_pattern1(pattern_pass_manager)
