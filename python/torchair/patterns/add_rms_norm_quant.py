__all__ = []

import functools
import sys

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._inductor.pattern_matcher import Match

from torchair import register_replacement, logger


def _extra_stream_scope_check(match: Match) -> bool:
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
                        f"Cross-stream operation detected in pattern match for AddRMSNormQuant. "
                        f"Multiple streams found: {non_default_streams}. "
                        f"Fusion is not supported for cross-stream operations."
                    )
                    return False

    if has_default and len(non_default_streams) > 0:
        logger.debug(
            f"Cross-stream operation detected in pattern match for AddRMSNormQuant. "
            f"Multiple streams found: {non_default_streams}. "
            f"Fusion is not supported for cross-stream operations."
        )
        return False

    return True


@functools.lru_cache(None)
def _register_replacement(epsilon):
    if 'torch_npu' not in sys.modules:
        logger.info(f'The AddRMSNormQuant fusion will only be enabled in a torch npu env.'
                    'When there is no torch_npu in the env, skip fusion.')
        return

    def pattern(rms_norm_input: torch.Tensor, residual: torch.Tensor,
                rms_norm_weight: torch.Tensor, scale: torch.Tensor,
                offset: torch.Tensor):
        """
        Pattern for AddRMSNormQuant fusion.
        """
        output = torch.ops.npu.npu_add_rms_norm(rms_norm_input, residual,
                                                rms_norm_weight, epsilon)
        out0 = output[0]
        out1 = output[2]
        quantized_output = torch.ops.npu.npu_quantize(
            out0, scale, offset, torch.qint8, -1, False)
        return quantized_output, out1

    def replacement(rms_norm_input: torch.Tensor, residual: torch.Tensor,
                    rms_norm_weight: torch.Tensor, scale: torch.Tensor,
                    offset: torch.Tensor):
        """
        Replacement for the AddRMSNormQuant fusion.
        """
        output = torch.ops.npu.npu_add_rms_norm_quant(
            rms_norm_input,
            residual,
            rms_norm_weight,
            # The inverse of scale is required by npu_add_rms_norm_quant kernel which is opposite to the npu_quantize kernel.
            1. / scale,
            offset,
            epsilon=epsilon)
        quantized_output = output[0]
        out1 = output[2]
        return quantized_output, out1

    def get_inputs():
        """
        Generate example inputs for the AddRMSNormQuant fusion pattern.
        """
        fake_mode = FakeTensorMode()
        with fake_mode:
            rms_norm_input = torch.randn(2, 4, device="npu")
            residual = torch.randn(2, 4, device="npu")
            rms_norm_weight = torch.randn(4, device="npu")
            scale = torch.tensor([1.0], device="npu")
            offset = torch.tensor([0.0], device="npu")
        return [rms_norm_input, residual, rms_norm_weight, scale, offset]

    register_replacement(
        search_fn=pattern,
        replace_fn=replacement,
        example_inputs=get_inputs(),
        extra_check=_extra_stream_scope_check
    )


common_epsilons = [1e-5, 1e-6]
for eps in common_epsilons:
    _register_replacement(eps)

### register converter for GE graph
if hasattr(torch.ops.npu, "npu_add_rms_norm_quant"):
    from torchair._ge_concrete_graph.ge_converter.converter_utils import *


    @register_fx_node_ge_converter(torch.ops.npu.npu_add_rms_norm_quant.default)
    def convert_npu_add_rms_norm_quant_default(
            x1: Tensor,
            x2: Tensor,
            gamma: Tensor,
            scales1,
            zero_points1=None,
            scales2=None,
            zero_points2=None,
            axis=-1,
            epsilon=1e-06,
            div_mode=True,
            meta_outputs: List[TensorSpec] = None
    ):
        raise NotImplementedError("torch.ops.npu.npu_add_rms_norm_quant.default ge_converter is not implemented!")
