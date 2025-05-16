import threading
from typing import Any, Dict, List, Tuple
import torch
from torch.fx.node import Argument, Target
from torchair.ge._ge_graph import compat_as_bytes, get_default_ge_graph
from torchair.core.utils import logger


local = threading.local()

 
class ScopeAttrs:
    def __init__(self):
        self._attribute_stack: List[Dict[str, str]] = []

    def push(self, attributes: Dict[str, str]):
        self._attribute_stack.append(attributes)

    def pop(self):
        if self._attribute_stack:
            return self._attribute_stack.pop()
        return None

    def apply(self, op):
        for attrs in self._attribute_stack:
            for key, value in attrs.items():
                op.attr[key].s = compat_as_bytes(str(value))
                logger.debug(f"Set attribute {key}: {value} on op: {op.name}")


import threading
from torchair.core.utils import logger
_GLOBAL_TAG_TO_STREAM = {}
_GLOBAL_LOCK = threading.Lock()

def _npu_get_or_create_stream_with_tag(tag: str):
    with _GLOBAL_LOCK:
        if tag in _GLOBAL_TAG_TO_STREAM.keys():
            logger.debug("get stream with tag = [%s] successfully", tag)
            return _GLOBAL_TAG_TO_STREAM[tag]
        import torch_npu
        stream = torch_npu.npu.Stream()
        _GLOBAL_TAG_TO_STREAM[tag] = stream
        logger.debug("create stream with tag = [%s] successfully", tag)
        return stream

def scope_enter(keys: List[str], values: List[str]):
    if not hasattr(local, 'scope_attr'):
        local.scope_attr = ScopeAttrs()
    key_value = dict(zip(keys, values))
    if "_user_stream_label" in key_value:
        for key, value in key_value.items():
            if key == "_user_stream_label":
                import torch_npu
                stream = _npu_get_or_create_stream_with_tag(value)
                torch_npu.npu.set_stream(stream)
                logger.debug("scope_enter: switch to stream with tag = [%s]", value)
    local.scope_attr.push(key_value)


def scope_exit():
    if hasattr(local, 'scope_attr'):
        popped_attrs = local.scope_attr.pop()
        if popped_attrs and '_user_stream_label' in popped_attrs:
            for key, value in popped_attrs.items():
                if key == "_user_stream_label":
                    import torch_npu
                    stream = _npu_get_or_create_stream_with_tag(value)
                    torch_npu.npu.set_stream(stream)
                    logger.debug("scope_exit: recovery to stream with tag = [%s]", value)




def apply_scope_attr(ops):
    if hasattr(local, 'scope_attr'):
        for op in ops:
            local.scope_attr.apply(op)


def guard_scope_attr(func):
    def wrapper(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        graph = get_default_ge_graph()
        num_ops = len(graph.op)
        ge_outputs = func(self, target, args, kwargs, meta_outputs)
        apply_scope_attr(graph.op[num_ops:])
        return ge_outputs

    return wrapper


def has_scope_attr():
    return hasattr(local, 'scope_attr') and len(local.scope_attr._attribute_stack) > 0
    