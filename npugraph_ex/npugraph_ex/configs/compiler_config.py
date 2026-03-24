"""Construct CompilerConfig configuration"""

__all__ = ["CompilerConfig"]

from typing import Any, Optional

from npugraph_ex.configs._option_base import OptionValue, CallableValue, NpuBaseConfig
from npugraph_ex.configs.aclgraph_config import _AclGraphConfig
from npugraph_ex.configs.debug_config import _DebugConfig
from npugraph_ex.configs.dump_config import _DataDumpConfig
from npugraph_ex.configs.experimental_config import _ExperimentalConfig
from npugraph_ex.configs.npugraphex_config import _NpuGraphExConfig


class CompilerConfig(NpuBaseConfig):
    """Set CompilerConfig configuration"""

    def __init__(self):
        self.force_eager: bool = False
        self.use_graph_pool = None
        self.reuse_graph_pool_in_same_fx: bool = True
        self.capture_limit: int = 64
        self.clone_input: bool = True
        self.clone_output: bool = False
        self.static_kernel_compile: bool = False
        self.frozen_parameter: bool = False
        self.remove_noop_ops: bool = True
        self.remove_cat_ops: bool = True
        self.inplace_pass: bool = True
        self.input_inplace_pass: bool = True
        self.pattern_fusion_pass: bool = True
        self.post_grad_custom_pre_pass: Callable = None
        self.post_grad_custom_post_pass: Callable = None
        self.dump_tensor_data: bool = False
        self.data_dump_stage: str = "optimized"
        self.data_dump_dir: str = "./"
        self._vllm_aclnn_static_kernel_sym_index: int = 0
        self._vllm_aclnn_static_kernel_sym_range: list = None
        self.super_kernel_optimize: bool = False
        self.super_kernel_optimize_options: dict = None
        self.super_kernel_debug_options: dict = None
        self.mode = OptionValue("npugraph_ex", ["npugraph_ex"])

        super(CompilerConfig, self).__init__()




    def as_dict(self):
        local_options, global_options = super().as_dict()
        local_options.update(global_options)
        return local_options, global_options


def _get_all_leaf_properties(obj: Any, prefix: str = ""):
    stack = [(prefix, obj)]
    leaves = []

    while stack:
        current_prefix, current_obj = stack.pop()

        try:
            attrs = vars(current_obj).copy()
        except TypeError:
            leaves.append((current_prefix.rstrip("."), current_obj))
            continue

        if not attrs:
            leaves.append((current_prefix.rstrip("."), current_obj))
            continue

        for key, value in attrs.items():
            current_path = f"{current_prefix}{key}"
            try:
                child_attrs = vars(value).copy()
            except TypeError:
                child_attrs = {}

            if child_attrs:
                stack.append((current_path + ".", value))
                continue
            if value is None:
                continue
            leaf_value = value.value if hasattr(value, "value") else value
            leaves.append((current_path, leaf_value))
    return leaves
