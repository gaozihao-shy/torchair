from collections import defaultdict
from typing import Any, Optional, List
from dataclasses import dataclass
import threading

import torch
from torch import fx
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.fx.passes.reinplace import reinplace, _maybe_get_inplace_op, _is_view_op

from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger

try:
    from torch._C._dynamo.guards import compute_overlapping_tensors
except ImportError:
    compute_overlapping_tensors = None
    logger.debug("function[compute_overlapping_tensors] is not support on torch < 2.6")

aten = torch.ops.aten

# Operators that don't depend on the tensor data
META_ONLY_OPS = {
    aten.sym_size.int,
    aten.sym_stride.int,
    aten.sym_numel.default,
    aten.sym_storage_offset.default,
}


def get_storage(t: torch.Tensor) -> int:
    return t.untyped_storage()._cdata


def get_node_storage(node: torch.fx.Node) -> Optional[int]:
    if "val" not in node.meta:
        return None
    if not isinstance(node.meta["val"], torch.Tensor):
        return None
    if not torch._C._has_storage(node.meta["val"]):
        return None
    return get_storage(node.meta["val"])


def _mutated_input_reinplace(gm: GraphModule) -> GraphModule:
    """
    Reinplaces in-placeable operations.
    If there are no uses of a view of the mutated arg after the current node,
    it is possible to inplace the op.
    This above algorithm could be justified by observing side effects. While
    we traverse the graph in forwards direction, only latter nodes could view
    side effects of the current node. If the current node is not used later as
    well as no view of this node is used later in the graph, then it is safe to
    inplace as there would be no way to observe the side effects.
    This condition is slightly different for graph inputs where they can only
    be inplaced if the above condition is true and there's a copy_ in the
    epilogue that signals that the caller wants to observe the mutation.

    Unlike JIT Inductor, AOTInductor currently unlifts weights and buffers from
    input args, so instead of checking mutation on placeholder, AOTInductor
    checks mutation on get_attr. This is subject to change in future.
    """

    graph = gm.graph
    copy_args_to_copy_nodes = {}
    # maps argument to the first copy_ node that mutates it.
    copy_nodes = {}
    to_replace_targets = set()
    storage_to_nodes = defaultdict(list)
    node_order: dict[Any, int] = {}
    for i, node in enumerate(reversed(graph.nodes)):
        node_order[node] = len(graph.nodes) - i - 1
        storage_to_nodes[get_node_storage(node)].append(node)
        if node.target == aten.copy_.default and node.args[0].op in (
                "placeholder",
                "get_attr",
        ):
            dst = node.args[0]
            src = node.args[1]
            copy_args_to_copy_nodes[(dst, src)] = node
            copy_nodes[dst] = node
            to_replace_targets.add(node.args[1])

    def any_use_of_views_after_node(node, shared_view_nodes, *, copy_node, mutated_arg):
        node_loc = node_order[node]
        copy_node_loc = node_order[copy_node] if copy_node is not None else None

        def is_meta_only_user(node):
            if _is_view_op(node.target):
                return all(is_meta_only_user(u) for u in node.users)
            return node.target in META_ONLY_OPS

        for view in shared_view_nodes:
            for user in view.users:
                user_loc = node_order[user]
                # Skip all users before node
                if user_loc <= node_loc:
                    continue
                # Ignore uses after the copy_ epilogue node, where the input
                # has already been mutated anyway
                if copy_node_loc is not None and copy_node_loc <= user_loc:
                    continue
                # Reinplacing does not change shape metadata
                if is_meta_only_user(user):
                    continue
                # If our graph looks like:
                # foo(mutated_arg)
                # mutated_arg.copy_(other)
                # then it's safe for us to reinplace foo because mutated_arg
                # will get overwritten anyways.
                if (
                        user.target is torch.ops.aten.copy_.default
                        and mutated_arg is user.args[0]
                ):
                    continue
                return True
        return False

    def can_inplace(node, mutated_arg):
        # ls should be a list of tensors that all shares the same storage.
        def _overlap(ls) -> bool:
            try:
                if compute_overlapping_tensors is not None:
                    return len(compute_overlapping_tensors(ls)) != 0
                else:
                    return True
            except GuardOnDataDependentSymNode:
                # If we fail with data dependent error we assume they all overlap.
                return True

        if isinstance(mutated_arg, (list, tuple)):
            # TODO Using _overlap here causes a several issues.
            unique_storages = set(get_node_storage(arg) for arg in mutated_arg)
            if len(unique_storages) != len(mutated_arg):
                # At least two Tensors in mutated_arg alias each other, so we can't reinplace it.
                # We can probably do better (that is, reinplace one of them and clone the other)
                # but that requires more work and mutable List[Tensor] are not that common.
                return False
            return all(can_inplace(node, arg) for arg in mutated_arg)

        if get_node_storage(mutated_arg) is None:
            return False

        shared_view_nodes = storage_to_nodes[get_node_storage(mutated_arg)]

        # Only keep tensor that might overlap with mutated_arg.
        shared_view_nodes = [
            v
            for v in shared_view_nodes
            if _overlap([mutated_arg.meta["val"], v.meta["val"]])
        ]

        if mutated_arg.op in ("placeholder", "get_attr"):
            # Get the first copy_ node that mutates the mutated_arg.
            copy_node = copy_nodes.get(mutated_arg, None)
            if copy_node is None:
                # There is no copy_ back to the candidate mutated_arg (which is a graph input).
                # Therefore the semantics of the program are that it does not mutate
                # mutated_arg, so we cannot re-inplace it.
                return False
            if any_use_of_views_after_node(
                node, shared_view_nodes, copy_node=copy_node, mutated_arg=mutated_arg
            ):
                return False

            return True
        elif any(view.op in ("placeholder", "get_attr") for view in shared_view_nodes):
            # This should never happen in auto_functionalize_v2 non-inference mode,
            # since all mutated_arg are bases.

            # If mutated arg is view of any of the inputs of the graph,
            # do not allow for inplacing.
            # This would require more sophisticated algorithm to handle
            return False
        else:
            return not any_use_of_views_after_node(
                node, shared_view_nodes, copy_node=None, mutated_arg=mutated_arg
            )

    replace_dict: dict[torch.fx.Node, torch.fx.Node] = {}
    for node in graph.nodes:
        if node in to_replace_targets:
            mutated_arg = node.args[0]
            inplace_op = _maybe_get_inplace_op(node.target)
            if inplace_op is None:
                logger.debug("cannot find an inplace op for node %s", node.target)
                continue
            if can_inplace(node, mutated_arg):
                # TODO: this doesn't properly remove copy epilogues for
                # ops that mutate multiple inputs. Need to revise the copy
                # node tracking logic to support the case.
                copy_node = copy_args_to_copy_nodes.get((mutated_arg, node))
                if copy_node is not None:
                    replace_dict[copy_node] = copy_node.args[0]
                node.target = inplace_op
    for node, replacement in replace_dict.items():
        while replacement in replace_dict:
            replacement = replace_dict[replacement]
        replace_dict[node] = replacement

        node.replace_all_uses_with(replacement)
        graph.erase_node(node)


def _reinplace_inplaceable_ops_pass(gm: GraphModule, *sample_args):
    """
    Given a fx.GraphModule, modifies it to perform "reinplacing". Just call torch.fx.passes.reinplace.
    Note: this pass can not deal with mutated inputs.
    """
    try:
        logger.debug("[_reinplace_inplaceable_ops_pass]processing reinplace_inplaceable_ops_pass for graph: %s", id(gm))
        gm = reinplace(gm, *sample_args)
        logger.debug("End to process reinplace inplaceable ops fx pass for graph: %s", id(gm))
    except NotImplementedError as e:
        raise e
    except Exception as e:
        raise RuntimeError("There is a bug in torch.fx.passes.reinplace module when torch < 2.5.0. Two possible"
                           " solutions: 1. upgrade torch version(>=2.5.0); 2. disable config by setting: "
                           "config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass=True") from e
    return gm


def _reinplace_input_mutated_ops(gm: GraphModule):
    """
    Given a fx.GraphModule, modifies it to perform "reinplacing", mutating the nodes of the graph.
        We try to handle the mutated input reinplace by reusing inductor fx pass for reinplacing input mutated ops,
        which is able to replace different op names(usually, in-place op and out-place op differ only
        slightly in their names. Specifically, the in-place op names are appended with a "_" compared to their
        out-place version) and not-first mutated args.
    """
    logger.debug("[_reinplace_input_mutated_ops]processing reinplace_input_mutated_ops_pass for graph: %s", id(gm))
    _mutated_input_reinplace(gm)
    logger.debug("End to process reinplace input mutated ops fx pass for graph: %s", id(gm))
    return gm


@dataclass
class WaitTensorInfo:
    ori_self_node: fx.Node
    dependency_node: fx.Node
    wait_tensor_as_input_node: List[fx.Node]

_GLOBAL_TAG_TO_EVENT = {}
_GLOBAL_LOCK = threading.Lock()
def _get_or_create_event_by_name(name: str):
    global _GLOBAL_TAG_TO_EVENT
    with _GLOBAL_LOCK:
        if name not in _GLOBAL_TAG_TO_EVENT:
            new_event = torch.npu.Event()
            _GLOBAL_TAG_TO_EVENT[name] = new_event
            logger.debug(f"Create new event {_GLOBAL_TAG_TO_EVENT[name]} with key {name}.")
            return True, new_event
        logger.debug(f"Get event {_GLOBAL_TAG_TO_EVENT[name]} for with key {name}.")
        return False, _GLOBAL_TAG_TO_EVENT[name]


def _get_wait_tensor_info(graph_module: fx.GraphModule):
    wait_tensor_info = {}
    for node in graph_module.graph.nodes:
        if str(node.target) != "air.wait_tensor.default":
            continue
        if len(node.all_input_nodes) != 2:
            raise RuntimeError(f"torch.ops.air.wait_tensor.default require input length is 2, "
                               f"but got {len(node.all_input_nodes())}")
        ori_self_node = node.all_input_nodes[0]
        dependency_node = node.all_input_nodes[1]
        wait_tensor_as_input_node = []
        for n in graph_module.graph.nodes:
            if node in n.all_input_nodes:
                wait_tensor_as_input_node.append(n)

        wait_tensor_info[node] = WaitTensorInfo(ori_self_node=ori_self_node,
                                                dependency_node=dependency_node,
                                                wait_tensor_as_input_node=wait_tensor_as_input_node)

        logger.debug(f"Get wait tensor info, wait_tensor_node: {node.name}, ori_self_node: {ori_self_node.name}, dependency_node: {dependency_node.name},"
                     f"wait_tensor_as_input_node: {wait_tensor_info}.")
    return wait_tensor_info


def _replace_wait_tensor_with_event(graph_module: fx.GraphModule, wait_tensor_info: dict):
    for node, info in reversed(wait_tensor_info.items()):
        # get or create event
        is_created, event = _get_or_create_event_by_name(info.dependency_node.name)
        if is_created:
            # dependency node is not in _GLOBAL_TAG_TO_EVENT, so need to record event
            with graph_module.graph.inserting_after(info.dependency_node): # insert record node after dependency node
                record_node = graph_module.graph.call_method("record", args=(event,))

        for wait_tensor_as_input_node in info.wait_tensor_as_input_node:
            # wait tensor will delete in graph, so exclude event.wait before wait_tensor
            if str(wait_tensor_as_input_node.target) != "air.wait_tensor.default":
                with graph_module.graph.inserting_before(wait_tensor_as_input_node): # insert wait node before node which use wait_tensor as input
                    wait_node = graph_module.graph.call_method("wait", args=(event,))

        # erase wait_tensor node
        node.replace_all_uses_with(info.ori_self_node)
        graph_module.graph.erase_node(node)
        logger.debug(f"Replace wait tensor node: {node.name} in graph[%s].")

    return graph_module.graph.lint()


def _is_event_wait(node: torch.fx.Node) -> bool:
    return node.op == "call_method" and node.target == "wait"

def _nodes_are_duplicate_wait(node1: torch.fx.Node, node2: torch.fx.Node) -> bool:
    return (
            _is_event_wait(node1) and
            _is_event_wait(node2) and
            node1.args == node2.args and
            node1.kwargs == node2.kwargs
    )


def _remove_duplicate_event_waits(graph_module: torch.fx.GraphModule) -> None:
    """Dedicated to deleting consecutive duplicate event wait nodes."""
    graph = graph_module.graph

    current_node = next((n for n in graph.nodes if n.op != "root"), None)
    while current_node:
        next_node = current_node.next
        if not next_node or next_node.op == "root":
            break

        if _nodes_are_duplicate_wait(current_node, next_node):
            next_node.replace_all_uses_with(current_node)
            graph.erase_node(next_node)
        else:
            current_node = next_node

def _apply_wait_tensor_replace(graph_module: fx.GraphModule):
    wait_tensor_info = _get_wait_tensor_info(graph_module)
    _replace_wait_tensor_with_event(graph_module, wait_tensor_info)
    _remove_duplicate_event_waits(graph_module)
    logger.debug("End to replace wait tensor with event in graph[%s].", id(graph_module))
    return len(wait_tensor_info) > 0


def _get_graph_endpoints(graph: torch.fx.Graph):
    """获取FX图的入口和输出节点"""
    # 将节点转换为列表方便索引操作
    nodes = list(graph.nodes)

    # 首节点是第一个节点
    entry_node = nodes[0]

    # 尾节点是最后一个output节点
    exit_node = nodes[-1]
    assert exit_node.op == "output", "Graph must have output node as last node"

    return entry_node, exit_node

# to keep capture multi stream in acl graph, insert event while stream switch
def _apply_stream_event_closure(graph_module: fx.GraphModule):
    scope_enter_nodes = []
    scope_exit_nodes = []
    for node in graph_module.graph.nodes:
        if str(node.target) == "air.scope_enter.default":
            scope_enter_nodes.append(node)
        elif str(node.target) == "air.scope_exit.default":
            scope_exit_nodes.append(node)
    if len(scope_enter_nodes) != len(scope_exit_nodes):
        raise RuntimeError(f"scope_enter node num is not equal to scope_exit node num, "
                           f"scope_enter node num: {len(scope_enter_nodes)}, scope_exit node num: {len(scope_exit_nodes)}")
    if len(scope_enter_nodes) == 0:
        logger.debug("No scope_enter node found in graph[%s], no need to insert event.", id(graph_module))
        return False

    # insert event record before graph input, inset event wait after scope_enter node
    first_node = next(iter(graph_module.graph.nodes))
    _, enter_event = _get_or_create_event_by_name(first_node.name)
    with graph_module.graph.inserting_before(first_node):
        graph_module.graph.call_method("record", args=(enter_event,))
    for node in scope_enter_nodes:
        with graph_module.graph.inserting_after(node):
            graph_module.graph.call_method("wait", args=(enter_event,))

    output_node = list(graph_module.graph.nodes)[-1]
    if output_node is None or output_node.op != "output":
        raise RuntimeError(f"Graph must have output node as last node, but got {output_node}")
    for node in scope_exit_nodes:
        # insert event record after scope_exit node, insert event wait before graph output
        _, exit_event = _get_or_create_event_by_name(node.name)
        with graph_module.graph.inserting_before(node):
            graph_module.graph.call_method("record", args=(exit_event,))
        with graph_module.graph.inserting_before(output_node):
            graph_module.graph.call_method("wait", args=(exit_event,))

    graph_module.graph.lint()
    logger.debug("End to insert event in graph[%s].", id(graph_module))
    return len(scope_enter_nodes) > 0


def apply_multi_stream_coordination(graph_module: fx.GraphModule):
    has_wait_tensor = _apply_wait_tensor_replace(graph_module)
    logger.debug('after _apply_wait_tensor_replace optimization, graph is %s', graph_module.graph)

    has_stream_scope = _apply_stream_event_closure(graph_module)
    logger.debug('after _apply_stream_event_closure optimization, graph is %s', graph_module.graph)
    return has_wait_tensor or has_stream_scope