__all__ = []

import torch
from torchair.patterns.pattern_pass_manager import _PatternPassManager
from torchair.patterns.npu_add_rms_norm_cast import _register_addrmsnormcast_pattern
from torchair.patterns.npu_add_rms_norm_dynamic_quant import _register_addrmsnormdynamicquant_pattern, _register_addrmsnormdynamicquant_pattern2

pattern_pass_manager = _PatternPassManager()


def _apply_pattern_passes(graph_module: torch.fx.GraphModule, example_inputs=None, config=None):
    # Register pattern replacement rules
    _register_addrmsnormdynamicquant_pattern()
    _register_addrmsnormdynamicquant_pattern2()
    _register_addrmsnormcast_pattern()

    # Apply all registered pattern replacements
    pattern_pass_manager.apply_pass(graph_module)