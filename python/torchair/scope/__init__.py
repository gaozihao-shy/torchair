import torch


def npu_wait_tensor(self: torch.Tensor,
                    dependency: torch.Tensor):
    from ._wait_tensor import _npu_wait_tensor
    return _npu_wait_tensor(self, dependency)


class _Scope:
    def __init__(self, attrs):
        self.attrs = attrs

    def __enter__(self):
        from ._scope import _npu_scope_enter
        return _npu_scope_enter(self.attrs)

    def __exit__(self, *args):
        from ._scope import _npu_scope_exit
        return _npu_scope_exit()


def npu_stream_switch(stream_tag: str, stream_priority: int = 0):
    return _Scope([
        ("_user_stream_label", stream_tag),
        ("_user_stream_priority", str(stream_priority))
    ])


def super_kernel(scope: str, options: str = ''):
    return _Scope([
        ("_super_kernel_scope", scope),
        ("_super_kernel_options", options)
    ])


def limit_core_num(op_aicore_num: int, op_vectorcore_num: int):
    return _Scope([
        ("_op_aicore_num", str(op_aicore_num)),
        ("_op_vectorcore_num", str(op_vectorcore_num))
    ])


def profiler_trace(index: str, mode: str):
    """
    Context manager that tags ops in its scope with profiling attributes.
    
    The first op is tagged if mode is "before" or "both",
    the last op is tagged if mode is "after" or "both",
    and a single-op scope with mode "both" is tagged "both".
    
    Args:
        index (str): Unique profiling ID.
        mode (str): Tagging mode—"before", "after", or "both".
    
    Example:
        with profiler_trace("layer1_trace", "before"):
            x = self.conv1(x)  # tagged as before
            x = self.relu(x)
    
        with profiler_trace("layer1_trace", "after"):
            x = self.conv1(x)
            x = self.relu(x)   # tagged as after
    
        with profiler_trace("layer1_trace", "both"):
            x = self.conv1(x)  # tagged as before
            x = self.relu(x)   # tagged as after
    
        with profiler_trace("layer1_trace", "both"):
            x = self.conv1(x)  # tagged as both
    """
    return _Scope([
        ("_profiler_trace_index", index),
        ("_profiler_trace_pos", mode)
    ])
