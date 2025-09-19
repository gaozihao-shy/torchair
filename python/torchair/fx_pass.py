__all__ = ["optimize_view_inplace_pattern", ]

import operator
from dataclasses import dataclass, asdict
from typing import List, Optional, Callable, Any, Dict, Tuple, Union, Set
import logging
import os
import sys

import torch
from torch.fx import GraphModule, Node, Proxy
from torch.fx.node import Argument, Target
from torch.utils._mode_utils import no_dispatch
from torch._dynamo.utils import detect_fake_mode
from torch._subclasses.fake_tensor import is_fake

from torchair.core.utils import logger


@dataclass
class InplaceOpInfo:
    inplace_op: Callable
    output_to_ref_input_idx_mapping: Dict[int, int]


_INPLACE_OPS_MAP = {
    torch.ops.npu.scatter_update.default: InplaceOpInfo(
        inplace_op=torch.ops.npu.scatter_update_.default,
        output_to_ref_input_idx_mapping={0: 0}
    ),
    torch.ops.npu.npu_scatter_nd_update.default: InplaceOpInfo(
        inplace_op=torch.ops.npu.npu_scatter_nd_update_.default,
        output_to_ref_input_idx_mapping={0: 0}
    ),
    torch.ops.npu.npu_quant_scatter.default: InplaceOpInfo(
        inplace_op=torch.ops.npu.npu_quant_scatter_.default,
        output_to_ref_input_idx_mapping={0: 0}
    ),
}


def find_optimization_pattern(graph_module: GraphModule) -> List:
    """
    * ***********************************************************************************************
    *            placeholder                        placeholder
    *              |       \                            |
    *           pre_view    \                        pre_view
    *              |         \                          |
    *       scatter_update   |        --->        scatter_update_
    *              |        /                           |
    *         post_view    /                        post_view
    *            /  \     /                             |
    *           /    \   /                              |
    *      other_op  copy_                          other_op
    * ***********************************************************************************************

    Due to the limitation that the inplace operator cannot directly enter the fx graph,
    it will be converted into a non inplace operator and inplace copy for implementation.
    However, this process will introduce two redundant data copies, so we need to optimize the graph
    as shown in the above figure, to simplify the memory copy in the graph.
    """

    def _get_other_to_args_copy_node(graph_module: GraphModule) -> List[Node]:
        graph = graph_module.graph

        all_target_copy_nodes = []
        for node in graph.nodes:
            if not (node.op == "call_function" and node.target == torch.ops.aten.copy_.default):
                continue
            if len(node.args) != 2:
                # undefined copy_ ops which inputs num is not 2, skip it.
                continue
            if not (node.args[0].op == "placeholder" and node.args[1].op != "placeholder"):
                # copy for inplace op must be from other op to placeholder
                continue
            if hasattr(node.args[0], "meta") and hasattr(node.args[1], "meta"):
                dst_shape = node.meta['val'].size()
                src_shape = node.meta['val'].size()
                # copy for inplace op must be of the same shape，broadcasting is unexpected.
                if dst_shape == src_shape:
                    all_target_copy_nodes.append(node)

        logger.debug('In fx_graph, find all copy_ node: %s', all_target_copy_nodes)
        return all_target_copy_nodes

    all_copy_nodes = _get_other_to_args_copy_node(graph_module)

    matched_pattern = []
    for copy_node in all_copy_nodes:
        post_view = copy_node.args[1]
        if not (post_view.op == "call_function" and post_view.target == torch.ops.aten.view.default):
            # just find case: data->view->non_inplace->view->copy_
            continue
        non_inplace_node = post_view.args[0]
        if not (non_inplace_node.op == "call_function" and non_inplace_node.target in _INPLACE_OPS_MAP.keys()):
            # just find non_inplace op that can be transfer to inplace op
            continue
        pre_view_index = _INPLACE_OPS_MAP[non_inplace_node.target].output_to_ref_input_idx_mapping[0]
        pre_view = non_inplace_node.args[pre_view_index]
        if not (pre_view.op == "call_function" and pre_view.target == torch.ops.aten.view.default):
            # pre op before non_inplace must be view
            continue
        if pre_view.args[0] == copy_node.args[0] and len(pre_view.users) == 1 and len(pre_view.args[0].users) == 2:
            # pre_view input_0 must be copy input_0
            # pre_view between data and non_inplace op must be used by only one op.
            # data op must be  used by pew_view and copy
            matched_pattern.append({
                "placeholder": pre_view.args[0],
                "pre_view": pre_view,
                "non_inplace": non_inplace_node,
                "post_view": post_view,
                "copy_": copy_node,
            })

    logger.debug('In fx_graph, find %s matched patterns, those are:  %s.', len(matched_pattern), matched_pattern)
    return matched_pattern


def optimize_view_inplace_pattern(graph_module: torch.fx.GraphModule) -> GraphModule:
    matched_patterns = find_optimization_pattern(graph_module)

    graph = graph_module.graph
    for pattern in matched_patterns:
        placeholder = pattern["placeholder"],
        pre_view = pattern["pre_view"]
        non_inplace_op = pattern["non_inplace"]
        post_view = pattern["post_view"]
        copy_ = pattern["copy_"]

        # insert inplace op to replace original non_inplace op
        with graph.inserting_after(non_inplace_op):
            inplace_op = graph.call_function(_INPLACE_OPS_MAP[non_inplace_op.target].inplace_op,
                                             non_inplace_op.args, non_inplace_op.kwargs)
            inplace_op.name = f"{non_inplace_op.name}_inplace"

        # update non_inplace op users
        non_inplace_op.replace_all_uses_with(inplace_op, propagate_meta=True)
        logger.debug('Replace non_inplace node %s by inserting new inplace node %s[op: %s, target: %s].',
                     non_inplace_op, inplace_op, inplace_op.op, inplace_op.target)

        # delete old copy node and non_inplace node
        graph.erase_node(copy_)
        graph.erase_node(non_inplace_op)

    # lint and recompile for graph
    graph_module.graph.lint()
    graph_module.recompile()
    return graph_module
