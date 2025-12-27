from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional, List, Callable, Dict, Set
import threading
import operator
import itertools

import torch
from torch import fx
from torch.fx import GraphModule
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
    storage_to_nodes: dict[StorageWeakRef, set[torch.fx.Node]] = defaultdict(set)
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
        # -------------------------- 校验下标在合法范围内 --------------------------
        npu_op_config = inplaceable_npu_ops.get(node.target, None)
        all_indices_valid = True
        if npu_op_config:
            # 多原地：使用配置的mutated_arg，任意一个下标无效则不处理
            for idx in npu_op_config.mutated_arg:
                if not (0 <= idx < len(schema.arguments)):
                    all_indices_valid = False
                    break
            if not all_indices_valid:
                continue
            # 执行多原地算子的额外校验
            if not npu_op_config.extra_check(node):
                continue

            mutated_arg_indices = npu_op_config.mutated_arg
        else:
            # 单原地：默认处理第一个参数（原逻辑）
            mutated_arg_indices = [0]

        # -------------------------- 校验下标对应的参数类型是TensorType --------------------------
        all_indices_are_tensor = True
        for arg_idx in mutated_arg_indices:
            # 校验该下标对应的参数类型是否为TensorType
            arg_schema = schema.arguments[arg_idx]
            if type(arg_schema.type) != torch.TensorType:
                all_indices_are_tensor = False
                break
        # 无有效待修改参数，跳过当前节点
        if not all_indices_are_tensor:
            continue

        input_output_map = {}
        if len(mutated_arg_indices) == 1:
            # 1a 这里输入输出类型大小是否一致，多原地算子不做校验，因为都是自定义算子，保持原来的逻辑
            self_arg = node.args[0]
            self_flattened = pytree.tree_leaves(self_arg.meta["fake_result"])
            node_flattened = pytree.tree_leaves(node.meta["fake_result"])    
            self_has_wrong_metadata = False
            if len(self_flattened) == len(node_flattened):
                for self_meta, node_meta in zip(self_flattened, node_flattened):
                    if self_meta.numel() != node_meta.numel():
                        self_has_wrong_metadata = True
                    if self_meta.dtype != node_meta.dtype:
                        self_has_wrong_metadata = True
                    # We also cannot re-inplace on tensors that have internal memory overlap.
                    # e.g. torch.ones(1).expand(4, 4).add_(1)
                    if torch._debug_has_internal_overlap(self_meta) == 1:
                        self_has_wrong_metadata = True
            # Here, we (optimistically) assume that a.resize(b) is valid to re-inplace,
            # Since users should never really be calling the functional "torch.ops.aten.resize"
            # op directly in their programs.
            if self_has_wrong_metadata and node.target != torch.ops.aten.resize.default:
                continue
            # 重复参数引用，自定义算子不做校验
            # ---- Step 1c: repeated self argument ----
            if len([x for x in node.args if x is self_arg]) > 1:
                # Step 1c:
                # Calling stuff like aten.mul_(a, a) isn't guaranteed to be sound,
                # so we prevent re-inplacing in this case.
                continue
        else:
            n_inplace = len(mutated_arg_indices)
            node_fake_flattened = pytree.tree_leaves(node.meta["fake_result"])   
            total_outputs = len(node_fake_flattened)
            # 获取输出对应的下标
            output_indices = list(range(total_outputs - n_inplace, total_outputs))
            # 输入和输出下标一一对应
            input_output_map = dict(zip(mutated_arg_indices, output_indices))



        # 存储每个待修改参数对应的可删除视图逆操作节点
        inplace_op_valid = True
        later_view_inverse_usages_list: List[Set[torch.fx.Node]] = []
        # -------------------------- 批量处理每个有效待修改参数（核心） --------------------------
        for arg_idx in mutated_arg_indices:
            # 再次校验：参数下标是否在node.args范围内（避免实际传参少于schema定义）
            if arg_idx >= len(node.args):
                all_indices_valid = False
                break
            
            # 待修改的参数节点（self_arg：原逻辑的node.args[0]扩展为任意有效下标）
            self_arg = node.args[arg_idx]
            # -------------------------- Step 1b: 输入/重复参数校验（原逻辑） --------------------------
            self_arg_storage = StorageWeakRef(self_arg.meta["fake_result"]._typed_storage())
            if self_arg_storage in input_storages:
                all_indices_valid = False
                break

            # -------------------------- Step 2: 后续使用校验（原逻辑） --------------------------
            self_aliases = storage_to_nodes[self_arg_storage]
            # First, we find all later usages of any of the aliases of self_arg.
            later_node_usages = _get_all_later_node_usages(
                self_aliases, node.meta["node_idx"]
            )
            later_view_inverse_node_usages = _get_view_inverse_node_usages(
                later_node_usages, self_aliases
            )
            can_reinplace = (
                len(later_node_usages - later_view_inverse_node_usages) == 0
            )
            # TODO 多流的逻辑需要增加
            if not can_reinplace:
                all_indices_valid = False
                break
            
            later_view_inverse_usages_list.append(later_view_inverse_node_usages)

            # ---- Step 3a: handle view_scatter ----
            # Step 3a: Special handling for when we see *_scatter operators.
            # When we see an operator like `b = torch.slice_scatter(a, ...)`,
            # instead of trying to "inplace" it into a.slice_scatter_(..._),
            # we would prefer to remove it from the graph entirely,
            # and instead copy_() the slice directly into the larger tensor.
            # See the description of the algorithm for a full example.
            if (
                node.target in _VIEW_INVERSE_MAP
                and node not in all_later_view_inverse_nodes_to_delete
            ):
                view_op = _VIEW_INVERSE_MAP[node.target]
                # Before:
                #   base_updated = torch.ops.aten.slice_scatter.default(base, mutated_slice, args...)
                # After:
                #   slice = torch.ops.aten.slice.default(base, args...)
                #   slice.copy_(mutated_slice)
                with gm.graph.inserting_before(node):
                    mutated_slice_node = node.args[1]
                    remaining_slice_args = node.args[2:]
                    slice_node = gm.graph.create_node(
                        "call_function",
                        view_op,
                        (self_arg,) + tuple(remaining_slice_args),
                        node.kwargs,
                    )
                    gm.graph.create_node(
                        "call_function",
                        torch.ops.aten.copy_.default,
                        (
                            slice_node,
                            mutated_slice_node,
                        ),
                        {},
                    )
                # Add the slice_scatter node to our "nodes to delete" list.
                all_later_view_inverse_nodes_to_delete.add(node)

            # -------------------------- Step 3b: 普通算子原地替换（原逻辑+多原地适配） --------------------------
            else:
                # 多原地：优先使用配置的inplace_op；单原地：使用自动推导的原地算子
                if npu_op_config:
                    maybe_inplace_op = npu_op_config.inplace_op
                else:
                    maybe_inplace_op = _maybe_get_inplace_op(node.target)
                
                if maybe_inplace_op is None:
                    inplace_op_valid = False
                    break
                node.target = maybe_inplace_op
            # ---- Step 4: update alias maps ----

            if not input_output_map:
                curr_node_storage = StorageWeakRef(
                    node.meta["fake_result"]._typed_storage()
                )
            else:
                out_idx = input_output_map[arg_idx]
                out_fake_tensor = node_fake_flattened[out_idx]
                curr_node_storage = StorageWeakRef(
                    out_fake_tensor._typed_storage()
                )

            storage_to_nodes[self_arg_storage].update(
                storage_to_nodes[curr_node_storage]
            )
            storage_to_nodes[curr_node_storage].update(
                storage_to_nodes[self_arg_storage]
            )

        if not all_indices_valid or not inplace_op_valid:
            continue
        
        # Need to remember the view_scatter view nodes we found so we can remove them alter.
        for usages in later_view_inverse_usages_list:
            all_later_view_inverse_nodes_to_delete.update(
                usages
            )

        # -------------------------- Step 4: 引用替换（批量处理多参数） --------------------------
        for idx, arg_idx in enumerate(mutated_arg_indices):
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