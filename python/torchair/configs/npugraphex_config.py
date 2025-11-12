__all__ = []

from torchair.configs._option_base import OptionValue, MustExistedPathValue
from torchair.configs._option_base import NpuBaseConfig


class _NpuGraphExConfig:
    """
    Config for NpuGraphEx option
    """
    TARGET_KWARG = "options"
    KEY_TO_ATTR_MAP = {
        "static_kernel_compile": "experimental_config.aclgraph._aclnn_static_shape_kernel",
        "static_kernel_compile_build_dir": "experimental_config.aclgraph._aclnn_static_shape_kernel_build_dir",
        "disable_reinplace_inplaceable_ops_pass": "debug.aclgraph.disable_reinplace_inplaceable_ops_pass",
        "disable_reinplace_input_mutated_ops_pass": "debug.aclgraph.disable_reinplace_input_mutated_ops_pass",
        "keep_inference_input_mutations": "experimental_config.keep_inference_input_mutations",
        "remove_noop_ops": "experimental_config.remove_noop_ops"   
        # More mapping relationships can be extended here
    }
    ALLOWED_KEYS = set(KEY_TO_ATTR_MAP.keys())

    def __init__(self) -> None:
        super(_NpuGraphExConfig, self).__init__()