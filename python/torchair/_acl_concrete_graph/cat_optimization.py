from typing import List, Optional, Tuple, Any

import torch
from torch.fx import GraphModule
from torchair.core.utils import logger
from torchair._utils.graph_utils import debug_compare_fx_graphs


def _to_serializable(value: Any) -> Any:
    if isinstance(value, torch.SymInt):
        return int(value)
    if isinstance(value, torch.SymFloat):
        return float(value)
    if isinstance(value, torch.SymBool):
        return bool(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, (list, tuple, torch.Size)):
        return [_to_serializable(v) for v in value]
    return value


def _get_out_variant(op_target) -> Optional[Any]:
    if hasattr(op_target, '_overloadpacket'):
        return getattr(op_target._overloadpacket, 'out', None)
    return None


def _has_out_variant(op_target) -> bool:
    return _get_out_variant(op_target) is not None


def _validate_cat_node(cat_node: torch.fx.Node) -> Tuple[bool, Optional[str]]:
    if len(cat_node.args) < 1:
        return False, "Missing arguments"

    tensors = cat_node.args[0]
    if not isinstance(tensors, (list, tuple)) or len(tensors) < 2:
        return False, "Need at least 2 tensors"

    dim = cat_node.args[1] if len(cat_node.args) >= 2 else cat_node.kwargs.get('dim', 0)
    if dim != 0:
        return False, f"Only supports dim=0, got dim={dim}"

    if 'val' not in cat_node.meta:
        return False, "Missing output metadata"

    for i, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.fx.Node) or tensor.op != 'call_function':
            return False, f"Input {i} is not a function call node"
        if 'val' not in tensor.meta:
            return False, f"Input {i} missing metadata"
        if not _has_out_variant(tensor.target):
            return False, f"Input {i} op {tensor.target} has no .out variant"
        if i > 0:
            prev_shape = tensors[i - 1].meta['val'].shape
            curr_shape = tensor.meta['val'].shape
            if len(prev_shape) != len(curr_shape):
                return False, "Incompatible tensor ranks"
            if any(prev_shape[d] != curr_shape[d] for d in range(1, len(curr_shape))):
                return False, "Shape mismatch on non-concat dimensions"

    return True, None


def _create_slice_node(gm: GraphModule, output_tensor: torch.fx.Node,
                       offset: int, size: int) -> torch.fx.Node:
    """Create slice node at dim=0."""
    return gm.graph.call_function(
        torch.ops.aten.slice.Tensor,
        args=(output_tensor, 0, offset, offset + size)
    )


def _create_out_op_node(gm: GraphModule, input_node: torch.fx.Node,
                        slice_node: torch.fx.Node) -> torch.fx.Node:
    """Create op node with .out parameter, preserving original kwargs."""
    out_op = _get_out_variant(input_node.target)
    kwargs = dict(input_node.kwargs) if input_node.kwargs else {}
    kwargs['out'] = slice_node
    target = out_op if out_op is not None else input_node.target
    return gm.graph.call_function(target, args=input_node.args, kwargs=kwargs)


@debug_compare_fx_graphs(pass_name="remove_cat_ops")
def optimize_cat_with_out_tensor(gm: GraphModule, config=None) -> GraphModule:
    cat_nodes = [n for n in gm.graph.nodes
                 if n.op == 'call_function' and n.target == torch.ops.aten.cat.default]

    if not cat_nodes:
        return gm

    from torchair._utils.graph_utils import add_stream_label_to_node_meta
    add_stream_label_to_node_meta(gm)

    logger.debug(f"[remove_cat_ops] Found {len(cat_nodes)} cat node(s)")

    optimized_count = 0

    for cat_node in cat_nodes:
        can_opt, reason = _validate_cat_node(cat_node)
        if not can_opt:
            logger.debug(f"Skip {cat_node.name}: {reason}")
            continue

        tensors = list(cat_node.args[0])
        output_meta = cat_node.meta['val']
        logger.debug(f"Optimizing {cat_node.name} ({len(tensors)} inputs)")

        cat_stream = cat_node.meta.get('stream_label')
        first_input = tensors[0]
        with gm.graph.inserting_before(first_input):
            if cat_stream is not None:
                gm.graph.call_function(
                    torch.ops.air.scope_enter.default,
                    args=(['_user_stream_label'], [cat_stream])
                )
            output_tensor = gm.graph.call_function(
                torch.ops.aten.empty.memory_format,
                args=(_to_serializable(output_meta.shape),),
                kwargs={
                    'dtype': output_meta.dtype,
                    'device': _to_serializable(output_meta.device),
                    'pin_memory': False,
                    'memory_format': None
                }
            )
            if cat_stream is not None:
                gm.graph.call_function(torch.ops.air.scope_exit.default, args=())

        output_tensor.meta['stream_label'] = cat_stream

        offset = 0
        replacement_map = {}
        node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}
        output_idx = node_to_idx.get(output_tensor, -1)
        for i, input_node in enumerate(tensors):
            input_meta = input_node.meta.get('val')
            if input_meta is None:
                logger.warning(f"Input node {input_node.name} missing metadata")
                continue
            insert_after = input_node
            insert_idx = node_to_idx.get(insert_after, -1)
            if insert_idx >= 0 and output_idx >= 0 and insert_idx < output_idx:
                insert_after = output_tensor
            size = _to_serializable(input_meta.shape[0])
            with gm.graph.inserting_after(insert_after):
                slice_node = _create_slice_node(gm, output_tensor, offset, size)
            with gm.graph.inserting_after(slice_node):
                out_op_node = _create_out_op_node(gm, input_node, slice_node)
            replacement_map[input_node] = out_op_node
            offset += size

        for old_node, new_node in replacement_map.items():
            old_node.replace_all_uses_with(new_node)
        cat_node.replace_all_uses_with(output_tensor)

        for node in reversed(list(replacement_map.keys()) + [cat_node]):
            if node in gm.graph.nodes and len(node.users) == 0:
                node.meta.clear()
                gm.graph.erase_node(node)

        optimized_count += 1

    if optimized_count > 0:
        gm.graph.lint()
        gm.recompile()
        logger.debug(f"remove_cat_ops: Optimized {optimized_count} cat node(s)")
    return gm
