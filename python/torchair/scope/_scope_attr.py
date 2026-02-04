import threading
from typing import Any, Dict, List, Tuple
import torch
from torch.fx.node import Argument, Target
from torchair.ge._ge_graph import compat_as_bytes, get_default_ge_graph
from torchair.core.utils import logger


local = threading.local()

 
class ScopeAttrs:
    def __init__(self):
        logger.debug(f"ScopeAttrs init")
        self._attribute_stack: List[Dict[str, str]] = []

    def push(self, attributes: Dict[str, str]):
        logger.debug(f"ScopeAttrs push attrs: {attributes}")
        self._attribute_stack.append(attributes)

    def pop(self):
        if not self._attribute_stack:
            return
        logger.debug(f"ScopeAttrs pop attrs, the lens of stack is: {len(self._attribute_stack)}")
        self._attribute_stack.pop()

    def top(self):
        if self._attribute_stack and len(self._attribute_stack) > 0:
            return self._attribute_stack[-1]
        return None

    def apply(self, op):
        for attrs in self._attribute_stack:
            for key, value in attrs.items():
                if key == "_super_kernel_scope" and value == '':
                    _safe_remove_attr(op, "_super_kernel_scope")
                    _safe_remove_attr(op, "_super_kernel_options")
                    break

                if key == "_op_exec_never_timeout":
                    op.attr[key].b = (value == "True")
                else:
                    op.attr[key].s = compat_as_bytes(str(value))
                logger.debug(f"Set attribute {key}: {value} on op: {op.name}")

    def scope_attr_info(self):
        return self._attribute_stack                  


def scope_enter(keys: List[str], values: List[str]):
    if not hasattr(local, 'scope_attr'):
        local.scope_attr = ScopeAttrs()
    local.scope_attr.push(dict(zip(keys, values)))


def scope_exit():
    """退出当前 scope。pop 前保存当前栈，供下一节点若发生退出边界 view 反推时打“刚退出的 scope”用。"""
    if hasattr(local, 'scope_attr') and local.scope_attr._attribute_stack:
        local.scope_attr_popped_stack = list(local.scope_attr.scope_attr_info())
        local.scope_attr.pop()


def apply_scope_attr(ops):
    if hasattr(local, 'scope_attr'):
        for op in ops:
            local.scope_attr.apply(op)


def _apply_scope_attr_stack(ops, scope_attr_stack: List[Dict[str, str]]):
    """对 ops 应用给定的 scope 属性栈（用于边界反推算子打“上一段”scope）。"""
    for op in ops:
        for attrs in scope_attr_stack:
            for key, value in attrs.items():
                if key == "_super_kernel_scope" and value == '':
                    _safe_remove_attr(op, "_super_kernel_scope")
                    _safe_remove_attr(op, "_super_kernel_options")
                    break
                if key == "_op_exec_never_timeout":
                    op.attr[key].b = (value == "True")
                else:
                    op.attr[key].s = compat_as_bytes(str(value))
                logger.debug(f"Set attribute {key}: {value} on op: {op.name}")


def guard_scope_attr(func):
    def wrapper(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        graph = get_default_ge_graph()
        num_ops = len(graph.op)
        with self.scope_attr_ctx(local.scope_attr.scope_attr_info() if hasattr(local, 'scope_attr') else []):
            ge_outputs = func(self, target, args, kwargs, meta_outputs)
        new_ops = graph.op[num_ops:]
        if new_ops and getattr(local, 'scope_boundary_flush_this_node', False):
            previous_level = getattr(local, 'scope_boundary_previous_level', -1)
            current_level = get_scope_level()
            if current_level > previous_level and hasattr(local, 'scope_attr'):
                scope_stack = local.scope_attr.scope_attr_info()
                _apply_scope_attr_stack(new_ops, scope_stack[:-1])
                if hasattr(local, 'scope_attr_popped_stack'):
                    del local.scope_attr_popped_stack
            elif current_level < previous_level and getattr(local, 'scope_attr_popped_stack', None):
                _apply_scope_attr_stack(new_ops, local.scope_attr_popped_stack)
                del local.scope_attr_popped_stack
            else:
                apply_scope_attr(new_ops)
                if hasattr(local, 'scope_attr_popped_stack'):
                    del local.scope_attr_popped_stack
        else:
            apply_scope_attr(new_ops)
        if hasattr(local, 'scope_boundary_flush_this_node'):
            local.scope_boundary_flush_this_node = False
        return ge_outputs

    return wrapper


def has_scope_attr():
    return hasattr(local, 'scope_attr') and len(local.scope_attr._attribute_stack) > 0


def get_scope_level():
    """获取当前的scope嵌套级别，用于检测scope边界变化"""
    if hasattr(local, 'scope_attr'):
        return len(local.scope_attr._attribute_stack)
    return 0


def _check_scope_boundary_crossed():
    """
    检查scope级别是否发生变化（跨越了scope边界）。
    当从scope外进入scope内，或从scope内退出到scope外时，返回True。
    用于在scope边界强制触发view反推，实现scope内外独立的view优化。
    同时保存 crossing 前的级别供 guard_scope_attr 对边界反推算子打“上一段”scope 用。
    """
    current_level = get_scope_level()
    if not hasattr(local, 'last_scope_level'):
        local.last_scope_level = 0

    last_level = local.last_scope_level
    local.scope_boundary_previous_level = last_level
    local.last_scope_level = current_level

    return last_level != current_level


def set_scope_boundary_flush_this_node(value: bool):
    """标记本节点是否因跨 scope 边界产生了 view 反推算子，供 guard_scope_attr 对这批算子打“上一段”scope。"""
    local.scope_boundary_flush_this_node = value


def reset_view_scope_tracking():
    """重置scope级别跟踪，用于新的编译会话开始时调用"""
    local.last_scope_level = 0
    if hasattr(local, 'scope_attr_popped_stack'):
        del local.scope_attr_popped_stack


_GLOBAL_TAG_TO_STREAM = {}
_GLOBAL_TAGGED_STREAM_LOCK = threading.Lock()


def _npu_get_or_create_stream_with_tag(tag: str):
    with _GLOBAL_TAGGED_STREAM_LOCK:
        if tag in _GLOBAL_TAG_TO_STREAM.keys():
            logger.debug(f"get stream with tag = {tag}, stream = {_GLOBAL_TAG_TO_STREAM[tag]} successfully")
            return _GLOBAL_TAG_TO_STREAM[tag]
        import torch_npu
        stream = torch_npu.npu.Stream()
        _GLOBAL_TAG_TO_STREAM[tag] = stream
        logger.debug(f"create stream = {stream} with tag = {tag} successfully")
        return stream


def guard_with_user_stream_scope(func):
    def wrapper(self, node):
        if not has_scope_attr() or local.scope_attr.top().get("_user_stream_label", None) is None:
            return func(self, node)
        user_stream_label = local.scope_attr.top().get("_user_stream_label")
        target_stream = _npu_get_or_create_stream_with_tag(user_stream_label)
        logger.debug(f"guard with user stream scope, node = {node}, "
                     f"user stream label = {user_stream_label}, target_stream = {target_stream}")
        with torch.npu.stream(target_stream):
            return func(self, node)
    return wrapper


def _safe_remove_attr(op, key):
    if key in op.attr:
        del op.attr[key]
        logger.debug(f"Removed attribute {key} on op: {op.name}")

