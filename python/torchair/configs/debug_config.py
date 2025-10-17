__all__ = []

from datetime import datetime, timezone
import os
import torch.distributed as dist
from torchair.configs._option_base import OptionValue, NpuBaseConfig, IntRangeValue, RegexValue
from torchair.core.utils import logger

INT64_MAX = 2 ** 63 - 1


def _timestamp():
    return datetime.now(tz=timezone.utc).strftime("%Y%m%d%H%M%S%f")


class _DebugBase(NpuBaseConfig):
    def __init__(self):
        self._path = OptionValue(None, None)

        super(_DebugBase, self).__init__()

    @property
    def enabled(self):
        return self.type.value is not None

    def full_path(self, name: str, *, with_timestap=True):
        if not self.enabled:
            return None

        path = "." if self._path.value is None else self._path.value
        rank_id = dist.get_rank() if dist.is_initialized() else 0

        if with_timestap:
            return f"{path}/{name}_rank_{rank_id}_pid_{os.getpid()}_ts_{_timestamp()}.{self.type.value}"
        else:
            return f"{path}/{name}_rank_{rank_id}_pid_{os.getpid()}.{self.type.value}"


class _Dump(_DebugBase):
    def __init__(self):
        self.type = OptionValue(None, ["txt", "pbtxt", "py"])
        super(_Dump, self).__init__()
        self._fixed_attrs.append('path')

    @property
    def path(self):
        return self._path.value

    @path.setter
    def path(self, value):
        self._path.value = os.path.realpath(value)


class _DataDump(_DebugBase):
    def __init__(self):
        self.filter = None
        self.op_names = RegexValue("", r'^[0-9a-zA-Z_" "/\\.]*$', "mul_1 add_1")
        self.type = OptionValue(None, ["npy"])
        super(_DataDump, self).__init__()
        self._fixed_attrs.append("filter")
        self._fixed_attrs.append('path')
        self._fixed_attrs.append('op_names')
        self._update_filter_from_op_names()

    def _update_filter_from_op_names(self):
        """根据 op_names 的值自动生成过滤函数"""
        # 如果 filter 不为 None，则不重新赋值
        if self.filter is not None:
            logger.debug(f'op_names: {op_names} is invalid because `_DataDump.filter` is not None')
            return

        # 检查 op_names 是否有值
        if not self.op_names or not self.op_names.value:
            self.filter = None
            return

        op_names_str = self.op_names.value.strip()
        if not op_names_str:
            self.filter = None
            return

        # 生成并设置过滤函数
        self.filter = self._create_filter_func(op_names_str)

    def _create_filter_func(self, op_names_str):
        """创建过滤函数"""
        def filter_func(node, op_names=op_names_str):
            return self._match_node(node, op_names)
        return filter_func

    def _match_node(self, node, op_names):
        """匹配节点是否符合过滤条件"""
        if not op_names:
            return None

        op_names = op_names.split()
        for pattern in op_names:
            # 只支持全字匹配
            if node.name == pattern:
                return node
        return None

    @property
    def path(self):
        return self._path.value

    @path.setter
    def path(self, value):
        self._path.value = os.path.realpath(value)
    
    def __setattr__(self, key, value):
        """覆盖 __setattr__ 方法，在 op_names 被修改时自动更新过滤器"""
        super().__setattr__(key, value)
        if key == 'op_names' and hasattr(self, 'op_names'):
            self._update_filter_from_op_names()


class _FxSummary(_DebugBase):
    def __init__(self):
        self.type = OptionValue(None, ["csv"])
        self.skip_compile = OptionValue(True, [True, False])
        super(_FxSummary, self).__init__()


class _AclGraphDebugConfig(NpuBaseConfig):
    """Config for aclgraph debug option"""

    def __init__(self) -> None:
        self.disable_reinplace_inplaceable_ops_pass = OptionValue(False, [True, False])
        self.disable_reinplace_input_mutated_ops_pass = OptionValue(False, [True, False])
        self.disable_mempool_reuse_in_same_fx = OptionValue(False, [True, False])
        self.enable_output_clone = OptionValue(False, [True, False])
        self.static_capture_size_limit = IntRangeValue(64, 1, INT64_MAX)

        super(_AclGraphDebugConfig, self).__init__()

    def as_dict(self):
        local_option = {}
        local_option["disable_mempool_reuse_in_same_fx"] = self.disable_mempool_reuse_in_same_fx.value
        local_option["enable_output_clone"] = self.enable_output_clone.value
        # static_capture_size_limit must be str(int), so int(static_capture_size_limit) is always safe.
        local_option["static_capture_size_limit"] = self.static_capture_size_limit.value

        return local_option


class _DebugConfig(NpuBaseConfig):
    """Config for aoe function"""

    def __init__(self):
        self.graph_dump = _Dump()
        self.data_dump = _DataDump()
        self.fx_summary = _FxSummary()
        self.run_eagerly = OptionValue(False, [True, False])
        self.aclgraph = _AclGraphDebugConfig()

        super(_DebugConfig, self).__init__()

    def as_dict(self):
        return {}, {}
