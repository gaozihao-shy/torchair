from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional, List, Callable, Dict, Set
import threading
import operator
import itertools

import torch
from torch import fx
from torch.fx import GraphModule, Node
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.fx.passes.reinplace import reinplace, _maybe_get_inplace_op, _is_view_op, _VIEW_INVERSE_MAP, _FunctionalizationMetadataProp

from torchair.core.utils import logger

try:
    from torch._C._dynamo.guards import compute_overlapping_tensors
except ImportError:
    compute_overlapping_tensors = None
    logger.debug("function[compute_overlapping_tensors] is not support on torch < 2.6")

try:
    from torch._dynamo.utils import ReinplaceCounters, ReInplaceTrigger
except ImportError:
    ReinplaceCounters = None
    ReInplaceTrigger = None
    logger.debug("function[ReinplaceCounters] and function[ReInplaceTrigger] is not support on torch < 2.6")

try:
    from torch.utils._ordered_set import OrderedSet
except Exception:
    logger.debug("function[OrderedSet] is not support on torch < 2.6")

from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree as pytree
from torch.utils._pytree import tree_map_only

@dataclass(frozen=True)
class InplaceableNpuOp:
    inplace_op: Callable[..., Any]
    mutated_arg: List[int]
    extra_check: Callable[[torch.fx.Node], bool] = lambda node: True


inplaceable_npu_ops: Dict[Callable[..., Any], InplaceableNpuOp] = {}


def reinplace(gm: torch.fx.GraphModule, *sample_args) -> torch.fx.GraphModule:
    """
    同时支持单/多原地算子的FX图优化：
    - 单原地：默认处理第一个参数（原逻辑）；
    - 多原地：从inplaceable_npu_ops读取mutated_arg（待修改参数下标），批量处理。
    关键修复：针对每个待修改参数下标独立校验类型是否为TensorType
    """
    # Step 0: 元信息传播（原逻辑）
    from torch._functorch import _FunctionalizationMetadataProp
    _FunctionalizationMetadataProp(gm).propagate(*sample_args)

    # 构建输入存储集合（原逻辑：标记程序输入张量，不允许原地修改）
    input_storages = {
        StorageWeakRef(node.meta["fake_result"]._typed_storage())
        for node in gm.graph.nodes
        if (
            node.op == "placeholder"
            and isinstance(node.meta["fake_result"], torch.Tensor)
        )
    }

    # 构建存储-节点别名映射（原逻辑）
    storage_to_nodes: dict[StorageWeakRef, set[Node]] = defaultdict(set)
    for n in gm.graph.nodes:
        if "fake_result" in n.meta:
            def _add_to_map(x):
                if isinstance(x, FakeTensor):
                    storage_to_nodes[StorageWeakRef(x._typed_storage())].add(n)
            pytree.tree_map_(_add_to_map, n.meta["fake_result"])

    # 待删除的视图逆操作节点集合
    all_later_view_inverse_nodes_to_delete = set()

    # Step 1-4: 逐节点处理（兼容单/多原地）
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        
        # 过滤非ATen算子/无参数的节点（原逻辑）
        if not isinstance(node.target, torch._ops.OpOverload):
            continue
        schema = node.target._schema
        if len(schema.arguments) < 1:
            continue

        # -------------------------- 关键改造：获取待修改参数下标（单/多原地） --------------------------
        # 1. 从多原地配置读取：优先使用用户配置的mutated_arg
        npu_op_config = inplaceable_npu_ops.get(node.target, None)
        if npu_op_config:
            # 多原地：使用配置的mutated_arg，先过滤无效下标（下标不能超过schema参数长度）
            mutated_arg_indices = [
                idx for idx in npu_op_config.mutated_arg 
                if 0 <= idx < len(schema.arguments)  # 补充schema参数长度校验
            ]
            # 执行多原地算子的额外校验
            if not npu_op_config.extra_check(node):
                continue
        else:
            # 单原地：默认处理第一个参数（原逻辑）
            mutated_arg_indices = [0]

        # -------------------------- 关键修复：过滤非TensorType的待修改参数 --------------------------
        valid_mutated_arg_indices = []
        for arg_idx in mutated_arg_indices:
            # 校验该下标对应的参数类型是否为TensorType
            arg_schema = schema.arguments[arg_idx]
            if type(arg_schema.type) == torch.TensorType:
                valid_mutated_arg_indices.append(arg_idx)
            else:
                valid_mutated_arg_indices = []
                break
        # 无有效待修改参数，跳过当前节点
        if not valid_mutated_arg_indices:
            continue

        # 存储每个待修改参数对应的可删除视图逆操作节点
        later_view_inverse_usages_list: List[Set[Node]] = []

        # -------------------------- 批量处理每个有效待修改参数（核心） --------------------------
        for arg_idx in valid_mutated_arg_indices:
            # 再次校验：参数下标是否在node.args范围内（避免实际传参少于schema定义）
            if arg_idx >= len(node.args):
                continue
            
            # 待修改的参数节点（self_arg：原逻辑的node.args[0]扩展为任意有效下标）
            self_arg = node.args[arg_idx]

            # -------------------------- Step 1a: 元信息校验（原逻辑） --------------------------
            self_flattened = pytree.tree_leaves(self_arg.meta["fake_result"])
            node_flattened = pytree.tree_leaves(node.meta["fake_result"])
            self_has_wrong_metadata = False
            if len(self_flattened) == len(node_flattened):
                for self_meta, node_meta in zip(self_flattened, node_flattened):
                    if self_meta.numel() != node_meta.numel():
                        self_has_wrong_metadata = True
                    if self_meta.dtype != node_meta.dtype:
                        self_has_wrong_metadata = True
                    if torch._debug_has_internal_overlap(self_meta) == 1:
                        self_has_wrong_metadata = True
            # 跳过元信息不匹配且非resize的算子
            if self_has_wrong_metadata and node.target != torch.ops.aten.resize.default:
                continue

            # -------------------------- Step 1b: 输入/重复参数校验（原逻辑） --------------------------
            try:
                self_arg_storage = StorageWeakRef(self_arg.meta["fake_result"]._typed_storage())
            except (KeyError, AttributeError):
                continue
            # 跳过程序输入张量
            if self_arg_storage in input_storages:
                continue
            # 跳过参数重复引用（如mul_(a,a)）
            if len([x for x in node.args if x is self_arg]) > 1:
                continue

            # -------------------------- Step 2: 后续使用校验（原逻辑） --------------------------
            self_aliases = storage_to_nodes.get(self_arg_storage, set())
            later_node_usages = _get_all_later_node_usages(self_aliases, node.meta["node_idx"])
            later_view_inverse_node_usages = _get_view_inverse_node_usages(later_node_usages, self_aliases)
            can_reinplace = len(later_node_usages - later_view_inverse_node_usages) == 0
            if not can_reinplace:
                continue
            
            later_view_inverse_usages_list.append(later_view_inverse_node_usages)

            # -------------------------- Step 3a: 视图逆操作处理（原逻辑） --------------------------
            if node.target in _VIEW_INVERSE_MAP and node not in all_later_view_inverse_nodes_to_delete:
                view_op = _VIEW_INVERSE_MAP[node.target]
                with gm.graph.inserting_before(node):
                    mutated_slice_node = node.args[1] if len(node.args) > 1 else None
                    remaining_slice_args = node.args[2:] if len(node.args) > 2 else ()
                    if mutated_slice_node is None:
                        continue
                    # 插入视图算子（如slice）
                    slice_node = gm.graph.create_node(
                        "call_function", view_op, (self_arg,) + tuple(remaining_slice_args), node.kwargs
                    )
                    # 插入copy_节点
                    gm.graph.create_node(
                        "call_function", torch.ops.aten.copy_.default, (slice_node, mutated_slice_node), {}
                    )
                all_later_view_inverse_nodes_to_delete.add(node)

            # -------------------------- Step 3b: 普通算子原地替换（原逻辑+多原地适配） --------------------------
            else:
                # 多原地：优先使用配置的inplace_op；单原地：使用自动推导的原地算子
                if npu_op_config:
                    maybe_inplace_op = npu_op_config.inplace_op
                else:
                    maybe_inplace_op = _maybe_get_inplace_op(node.target)
                
                if maybe_inplace_op is None:
                    continue
                node.target = maybe_inplace_op

            # -------------------------- 存储别名映射更新（原逻辑） --------------------------
            try:
                curr_node_storage = StorageWeakRef(node.meta["fake_result"]._typed_storage())
                storage_to_nodes[self_arg_storage].update(storage_to_nodes[curr_node_storage])
                storage_to_nodes[curr_node_storage].update(storage_to_nodes[self_arg_storage])
            except (KeyError, AttributeError):
                continue

            # 记录可删除的视图逆操作节点
            all_later_view_inverse_nodes_to_delete.update(later_view_inverse_node_usages)

        # -------------------------- Step 4: 引用替换（批量处理多参数） --------------------------
        for idx, arg_idx in enumerate(valid_mutated_arg_indices):
            if idx >= len(later_view_inverse_usages_list):
                continue
            # 再次校验参数下标范围
            if arg_idx >= len(node.args):
                continue
            self_arg = node.args[arg_idx]
            later_view_inverse_node_usages = later_view_inverse_usages_list[idx]
            
            # 遍历待替换的旧节点（当前节点+视图逆操作节点）
            for old in itertools.chain([node], later_view_inverse_node_usages):
                new = self_arg  # 新节点为当前待修改的参数
                # 筛选后续使用的节点
                nodes_to_update = [
                    n for n in old.users if n.meta.get("node_idx", -1) > node.meta["node_idx"]
                ]
                if not nodes_to_update:
                    continue

                # 定义引用替换函数
                def replace_arg(a):
                    if isinstance(a, Node) and a == old:
                        return new
                    return a

                # 替换下游节点的参数/关键字参数
                for node_to_update in nodes_to_update:
                    node_to_update.args = tree_map_only(Node, replace_arg, node_to_update.args)
                    node_to_update.kwargs = tree_map_only(Node, replace_arg, node_to_update.kwargs)

                    # -------------------------- 存储映射更新（视图算子） --------------------------
                    old_flattened_res = pytree.tree_leaves(old.meta.get("fake_result", []))
                    node_flattened_res = pytree.tree_leaves(node_to_update.meta.get("fake_result", []))

                    old_res_storage = {
                        StorageWeakRef(x._typed_storage())
                        for x in old_flattened_res if isinstance(x, FakeTensor)
                    }
                    node_res_storage = {
                        StorageWeakRef(x._typed_storage())
                        for x in node_flattened_res if isinstance(x, FakeTensor)
                    }

                    if (len(old_res_storage) == 1 and len(node_res_storage) == 1 and 
                        old_res_storage == node_res_storage):
                        new_flattened_res = pytree.tree_leaves(new.meta.get("fake_result", []))
                        new_res_storage = {
                            StorageWeakRef(x._typed_storage())
                            for x in new_flattened_res if isinstance(x, FakeTensor)
                        }
                        if len(new_res_storage) != 1:
                            continue
                        (new_ref,) = new_res_storage
                        (node_ref,) = node_res_storage
                        storage_to_nodes[node_ref].update(storage_to_nodes[new_ref])
                        storage_to_nodes[new_ref].update(storage_to_nodes[node_ref])

    # -------------------------- Step 5: 删除冗余视图逆操作节点（原逻辑+鲁棒性） --------------------------
    # 过滤无效节点（已删除/不在图中）
    valid_nodes_to_delete = []
    graph_nodes = set(gm.graph.nodes)
    for to_delete in all_later_view_inverse_nodes_to_delete:
        if to_delete in graph_nodes and not getattr(to_delete, "_erased", False):
            valid_nodes_to_delete.append(to_delete)
    
    # 批量删除
    for to_delete in valid_nodes_to_delete:
        try:
            gm.graph.erase_node(to_delete)
        except Exception:
            continue

    # 重新编译图
    gm.recompile()
    return gm