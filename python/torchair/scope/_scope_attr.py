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
    """对 ops 应用给定的 scope 属性栈（与 ScopeAttrs.apply 逻辑一致）。"""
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


def _clear_popped_stack():
    if hasattr(local, 'scope_attr_popped_stack'):
        del local.scope_attr_popped_stack


# 已知的 scope 相关属性 key，用于“无 scope”时彻底清除，避免被其它路径误打标
_SCOPE_ATTR_KEYS = frozenset(
    {"_super_kernel_scope", "_super_kernel_options", "_stream_scope", "_user_stream_label", "_op_exec_never_timeout"}
)


def _clear_scope_attrs_from_ops(ops, keys_to_clear):
    """从 ops 上移除指定 scope 相关属性，使算子处于“无该层 scope”状态。"""
    for op in ops:
        for key in keys_to_clear:
            if key == "_super_kernel_scope":
                _safe_remove_attr(op, "_super_kernel_scope")
                _safe_remove_attr(op, "_super_kernel_options")
            elif key in op.attr:
                _safe_remove_attr(op, key)


def _clear_all_scope_attrs_from_ops(ops):
    """从 ops 上移除所有已知的 scope 相关属性，确保算子无 scope 标。"""
    for op in ops:
        for key in _SCOPE_ATTR_KEYS:
            if key == "_super_kernel_scope":
                _safe_remove_attr(op, "_super_kernel_scope")
                _safe_remove_attr(op, "_super_kernel_options")
            elif key in op.attr:
                _safe_remove_attr(op, key)


def _apply_scope_to_new_ops(new_ops):
    """
    根据本节点是否处于 scope 边界及方向，对 new_ops 打 scope。
    - 进入边界：前 flush_count 个为“上一段”反推 → 打 stack[:-1] 或清除；其余打当前 stack
    - 退出边界：前 flush_count 个为反推 → 打 popped_stack；其余打当前 stack
    - 否则：整批打当前 stack
    """
    if not new_ops:
        return
    is_boundary_flush = getattr(local, 'scope_boundary_flush_this_node', False)
    if not is_boundary_flush:
        apply_scope_attr(new_ops)
        return

    previous_level = getattr(local, 'scope_boundary_previous_level', -1)
    current_level = get_scope_level()
    flush_count = getattr(local, 'scope_boundary_flush_op_count', 0)
    n_flush = min(flush_count, len(new_ops)) if 0 < flush_count <= len(new_ops) else 0

    if current_level > previous_level:
        # 进入边界：仅前 n_flush 个反推算子属于上一段；其余为本节点算子打当前 scope
        if hasattr(local, 'scope_attr'):
            prev_stack = local.scope_attr.scope_attr_info()[:-1]
            if n_flush > 0:
                if prev_stack:
                    _apply_scope_attr_stack(new_ops[:n_flush], prev_stack)
                else:
                    # 上一段无 scope，反推算子应无任何 scope 标；彻底清除已知 scope 属性
                    _clear_all_scope_attrs_from_ops(new_ops[:n_flush])
            if n_flush < len(new_ops):
                apply_scope_attr(new_ops[n_flush:])
        _clear_popped_stack()
    elif current_level < previous_level and getattr(local, 'scope_attr_popped_stack', None):
        # 退出边界：仅“反推产生的”算子打刚退出的 scope，本节点算子打当前 scope
        popped_stack = local.scope_attr_popped_stack
        if n_flush > 0:
            _apply_scope_attr_stack(new_ops[:n_flush], popped_stack)
        if n_flush < len(new_ops):
            apply_scope_attr(new_ops[n_flush:])
        _clear_popped_stack()
    else:
        apply_scope_attr(new_ops)
        _clear_popped_stack()


def guard_scope_attr(func):
    def wrapper(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        graph = get_default_ge_graph()
        num_ops = len(graph.op)
        with self.scope_attr_ctx(local.scope_attr.scope_attr_info() if hasattr(local, 'scope_attr') else []):
            ge_outputs = func(self, target, args, kwargs, meta_outputs)
        _apply_scope_to_new_ops(graph.op[num_ops:])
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


# ---------- View 在 scope 边界的反推与打标（guard_view_input 与 guard_scope_attr 协同） ----------
# 使用到的 thread-local：last_scope_level, scope_boundary_previous_level, scope_boundary_flush_this_node,
# scope_boundary_flush_op_count, scope_attr_popped_stack（见各函数与 reset_view_scope_tracking）


def _check_scope_boundary_crossed():
    """是否刚跨过 scope 边界（进入或退出）。会更新 last_scope_level 并写入 scope_boundary_previous_level。"""
    current_level = get_scope_level()
    if not hasattr(local, 'last_scope_level'):
        local.last_scope_level = 0
    last_level = local.last_scope_level
    local.scope_boundary_previous_level = last_level
    local.last_scope_level = current_level
    return last_level != current_level


def set_scope_boundary_flush_this_node(value: bool):
    """本节点是否因跨边界触发了 view 反推（供 guard_scope_attr 决定用上一段/popped/当前 scope）。"""
    local.scope_boundary_flush_this_node = value


def set_scope_boundary_flush_op_count(count: int):
    """本节点中由 optimize_view 新增的 GE 算子数量（退出边界时仅对这些打 popped scope）。"""
    local.scope_boundary_flush_op_count = count


def reset_view_scope_tracking():
    """新编译会话开始时调用，清空 scope 级别与边界相关状态。"""
    local.last_scope_level = 0
    _clear_popped_stack()
    if hasattr(local, 'scope_boundary_flush_op_count'):
        del local.scope_boundary_flush_op_count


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

