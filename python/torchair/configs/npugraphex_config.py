__all__ = []

class _NpuGraphExConfig:
    """
    Config for NpuGraphEx option
    """
    OPTIONS_TO_CONFIG_MAP = {
        "static_kernel_compile": "experimental_config.aclgraph._aclnn_static_shape_kernel",
        "inplace_pass": "debug.aclgraph.disable_reinplace_inplaceable_ops_pass",
        "input_inplace_pass": "debug.aclgraph.disable_reinplace_input_mutated_ops_pass",
        "keep_inference_input_mutations": "experimental_config.keep_inference_input_mutations",
        "remove_noop_ops": "experimental_config.remove_noop_ops",
        "graph_dump_type": "debug.graph_dump.type",
        "graph_dump_path": "debug.graph_dump.path",
        "force_eager": "debug.run_eagerly",
        "pattern_fusion_pass": "experimental_config.pattern_fusion_pass"
        
        
        # More mapping relationships can be extended here
    }
    OPTIONS_TO_CONFIG_TRANSFORMATIONS = {

        "inplace_pass": lambda x: not x,
        # More mapping relationships transformmations can be extended here
    }
    ALLOWED_OPTIONS = set(OPTIONS_TO_CONFIG_MAP.keys())

    def __init__(self) -> None:
        super(_NpuGraphExConfig, self).__init__()