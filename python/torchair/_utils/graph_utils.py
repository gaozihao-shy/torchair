__all__ = []

import copy
import functools
import logging
import os
import warnings
import time
from collections import Counter
from typing import List, Optional, Callable, Any, Dict, Tuple, Union

import torch
from networkx.algorithms.assortativity.correlation import degree_assortativity_coefficient
from torch import fx
from torch.fx import Graph, GraphModule, Node

from torchair.core.utils import logger


def add_stream_label_to_node_meta(graph_module: torch.fx.GraphModule) -> None:
    """
    Add stream labels to nodes in the FX graph based on their scope.
    - Nodes within a stream scope: meta["stream_label"] = corresponding stream label
    - Nodes outside a stream scope: meta["stream_label"] = None (default stream)

    Args:
        graph_module (torch.fx.GraphModule): The FX graph module to set stream labels

    Note: Those stream labels set by this interface are temporary tag.
          Please proactively call this interface to set for all nodes before using stream_label attr in node meta.
    """

    scope_enter_nodes_stack = []
    current_stream = None

    for node in graph_module.graph.nodes:
        if not hasattr(node, 'meta'):
            # Some node may not have 'meta' attr, such as int placeholder
            node.meta = {}

        if str(node.target) == "air.scope_enter.default":
            is_user_stream = len(node.args) > 0 and '_user_stream_label' in node.args[0]
            current_stream = node.args[1][0] if is_user_stream and len(node.args) > 1 else None
            node.meta["stream_label"] = current_stream
            scope_enter_nodes_stack.append(node)

        elif str(node.target) == "air.scope_exit.default":
            node.meta["stream_label"] = current_stream
            if scope_enter_nodes_stack:
                scope_enter_nodes_stack.pop()
                current_stream = scope_enter_nodes_stack[-1].args[1][0] if scope_enter_nodes_stack and len(
                    scope_enter_nodes_stack[-1].args) > 1 else None

        else:
            node.meta["stream_label"] = current_stream

    logger.debug('End to add stream labels to all FX nodes in graph %s', id(graph_module))
    graph_module.graph.lint()


def verify_nodes_on_same_stream(nodes: List[torch.fx.Node]) -> bool:
    """
    Verify that all input nodes are on the same stream

    Args:
        nodes (List[torch.fx.Node]): The nodes to verify stream labels
    """

    all_streams = []
    # No need to check nodes_on_same_stream if there is only one node.
    if len(nodes) < 2:
        return True

    for node in nodes:
        if not hasattr(node, 'meta') or 'stream_label' not in node.meta:
            logger.debug("There is some node without steam label, the verification interface return False. "
                         "Current node is %s.", node.target)
            return False

        current_stream = node.meta.get("stream_label")
        all_streams.append(current_stream)

    if len(set(all_streams)) > 1:
        logger.debug("There is more than one stream in the input nodes, the verification interface return False."
                     "All nodes and stream labels are %s.", dict(zip(nodes, all_streams)))
        return False

    return True


def _is_inplace_node(node: Node):
    # simple analysis of function schema to determine
    # if this is an inplace variant, it might not
    # be entirely correct, but it's good enough for now.
    if isinstance(node.target, str):
        return node.target.endswith("_")
    elif hasattr(node.target, 'overloadpacket') and hasattr(node.target.overloadpacket, '__name__'):
        return node.target.overloadpacket.__name__.endswith("_")
    else:
        return False


def _find_mutated_user_inputs(gm: fx.GraphModule):
    from torchair._acl_concrete_graph.graph_pass import inplaceable_npu_ops
    inplace_ops_mutated_indices = {inplaceable_op.inplace_op: inplaceable_op.mutated_arg
                                   for _, inplaceable_op in inplaceable_npu_ops.items()}

    inplace_node_args_list = []
    placeholder_args = set()
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            placeholder_args.add(node.target)
        elif _is_inplace_node(node):
            inplace_node_args_list.append(node.args[0].name)
        elif node.target in inplace_ops_mutated_indices:
            for idx in inplace_ops_mutated_indices[node.target]:
                inplace_node_args_list.append(node.args[idx].name)

    return [arg for arg in inplace_node_args_list if arg in placeholder_args]


def run_with_timing_if_debug(phase_name: str = None):
    def decorator(func):
        def wrapper(*args, **kwargs):
            if logger.isEnabledFor(logging.DEBUG):
                effective_phase_name = phase_name if phase_name is not None else func.__name__
                start_time = time.perf_counter()
                result = func(*args, **kwargs)
                cost_time = time.perf_counter() - start_time
                logger.debug(
                    f"The operation of {effective_phase_name} phase (function name: {func.__name__}) cost {cost_time:.10f}s.")
                return result
            else:
                return func(*args, **kwargs)
        import functools
        functools.update_wrapper(wrapper, func)
        return wrapper
    return decorator


def compare_fxgraph_diff_if_debug(pass_name: str = None):
    def decorator(pass_fn):
        def wrapper(*args, **kwargs):
            if logger.isEnabledFor(logging.DEBUG):
                return _execute_with_fxgraph_comparison(pass_fn, pass_name, args, kwargs)
            return pass_fn(*args, **kwargs)
        import functools
        functools.update_wrapper(wrapper, pass_fn)
        return wrapper
    return decorator


def wrap_compare_fxgraph_diff_if_debug(pass_fn: Callable, pass_name: str = None):
    @functools.wraps(pass_fn)
    def wrapper_compare(*args, **kwargs):
        if logger.isEnabledFor(logging.DEBUG):
            return _execute_with_fxgraph_comparison(pass_fn, pass_name, args, kwargs)
        return pass_fn(*args, **kwargs)
    return wrapper_compare


def _execute_with_fxgraph_comparison(pass_fn: Callable, pass_name: str, *args, **kwargs):
    effective_fx_pass_name = pass_name if pass_name is not None else pass_fn.__name__
    gm = next((arg for arg in args if isinstance(arg, GraphModule)), None)
    before_node_info = _get_node_info(list(gm.graph.nodes)) if gm is not None else None
    before_time = time.perf_counter()
    result = pass_fn(*args, **kwargs)
    pass_cost_time = time.perf_counter() - before_time
    after_node_info = _get_node_info(list(gm.graph.nodes))
    _compare_fxgraph_diff(before_node_info, after_node_info, effective_fx_pass_name, pass_cost_time)
    return result


def _compare_fxgraph_diff(before_node_info: Dict, after_node_info: Dict, pass_name: str, pass_cost_time=0.0) -> None:
    if before_node_info is None or after_node_info is None:
        logger.warning("The before_node_info or after_node_info is None, skip compare fxgraph differences.")
        return

    headers = ["name", "cnt(before)", "cnt(after)", "diff"]

    # node name diff
    removed_names = list(set(before_node_info['node_names']) - set(after_node_info['node_names']))
    added_names = list(set(after_node_info['node_names']) - set(before_node_info['node_names']))

    # ops diff
    before_ops_dict = dict(before_node_info['node_ops'])
    after_ops_dict = dict(after_node_info['node_ops'])
    ops_diff_str = _tabulate(_merge_diff_list(before_ops_dict, after_ops_dict), headers)

    # targets diff
    before_targets_dict = before_node_info['node_targets']
    after_targets_dict = after_node_info['node_targets']
    targets_diff_str = _tabulate(_merge_diff_list(before_targets_dict, after_targets_dict), headers)

    logger.debug(f"After fx graph pass({pass_name}) optimization:\n" +
                 (f"    cost {pass_cost_time:.10f}s,\n" if pass_cost_time > 0 else "") +
                 f"    before {before_node_info['total_count']} nodes, after {after_node_info['total_count']} nodes,\n"
                 f"    removed nodes: {removed_names},\n"
                 f"    added nodes: {added_names},\n"
                 f"    operations statistics:\n {ops_diff_str}\n\n"
                 f"    targets statistics:\n {targets_diff_str}")


def _get_node_info(nodes):
    import types
    total_count = len(nodes)
    node_names = []
    node_ops = []
    node_targets = []
    for node in nodes:
        node_names.append(node.name)
        node_ops.append(node.op)
        node_targets.append(node._pretty_print_target(node.target))

    return {
        'total_count': total_count,
        'node_names': node_names,
        'node_ops': Counter(node_ops),
        'node_targets': Counter(node_targets),
    }


def _tabulate(data: List[List], headers: Optional[List[str]] =None, indentation_symbol: str=" "*4) -> str:
    num_cols = max(len(row) for row in data)
    num_cols = max(num_cols, len(headers)) if headers else num_cols
    widths = [0] * num_cols

    if headers:
        for i, header in enumerate(headers):
            if i < num_cols:
                widths[i] = max(widths[i], len(str(header)))

    for row in data:
        for i, cell in enumerate(row):
            if i < num_cols:
                cell_str = str(cell)
                widths[i] = max(widths[i], len(cell_str))

    widths = [max(w, 2) for w in widths]

    lines = []
    column_padding_symbol = " "*2
    if headers:
        header_cells = []
        for i, (header, width) in enumerate(zip(headers, widths)):
            if i == 0:
                header_cells.append(str(header).ljust(width))
            else:
                header_cells.append(str(header).rjust(width))
        lines.append(indentation_symbol + column_padding_symbol.join(header_cells))

        separator = ["-" * w for w in widths]
        lines.append(indentation_symbol + column_padding_symbol.join(separator))

    for row in data:
        row_cells = []
        padded_row = list(row) + [""] * (num_cols - len(row))
        for i, (cell, width) in enumerate(zip(padded_row, widths)):
            cell_str = str(cell)
            if i == 0:
                row_cells.append(cell_str.ljust(width))
            else:
                row_cells.append(cell_str.rjust(width))
        lines.append(indentation_symbol + column_padding_symbol.join(row_cells))
    return "\n".join(lines)


def _merge_diff_list(before_dict, after_dict):
    merged_diff = []
    sum_before = sum(before_dict.values())
    sum_after = sum(after_dict.values())
    merged_diff.append(["total", sum_before, sum_after, sum_after - sum_before])
    all_keys = set(before_dict.keys()).union(after_dict.keys())
    for key in all_keys:
        before_value = before_dict.get(key, 0)
        after_value = after_dict.get(key, 0)
        diff_item = [key, before_value, after_value, after_value - before_value]
        merged_diff.append(diff_item)
    return merged_diff