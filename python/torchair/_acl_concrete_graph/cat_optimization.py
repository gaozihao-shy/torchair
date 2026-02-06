import torch
from torch.fx import GraphModule
from torchair.core.utils import logger
from typing import List, Optional, Tuple, Any, Dict, Set


def _to_serializable(value: Any) -> Any:
    """Convert value to serializable form (handles SymInt, SymFloat, device, etc.)."""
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
    """Get .out variant of operator if exists."""
    if hasattr(op_target, '_overloadpacket'):
        return getattr(op_target._overloadpacket, 'out', None)
    return None


def _has_out_variant(op_target) -> bool:
    """Check if operator supports .out variant."""
    return _get_out_variant(op_target) is not None


def _get_event_ops() -> Tuple[dict, Set]:
    """Get available event operation targets and their target set for fast lookup.

    Returns:
        Tuple of (ops_dict, ops_target_set):
        - ops_dict: {key: op_target} mapping for each event type
        - ops_target_set: set of all op targets for O(1) membership test
    """
    if not hasattr(torch.ops, 'air'):
        return {}, set()

    air_ops = torch.ops.air
    ops = {}
    for name, key in [('record', 'record'), ('wait', 'wait'),
                      ('tagged_event_record', 'tagged_record'),
                      ('tagged_event_wait', 'tagged_wait')]:
        if hasattr(air_ops, name):
            ops[key] = getattr(air_ops, name).default
    return ops, set(ops.values())


def _is_event_op(node: torch.fx.Node, event_target_set: Set) -> bool:
    """Check if a node is an event synchronization operation."""
    return (node.op == 'call_function' and
            event_target_set and
            node.target in event_target_set)


def _has_cross_stream_sync(prev_node: torch.fx.Node,
                           next_node: torch.fx.Node,
                           all_nodes: List[torch.fx.Node],
                           node_to_idx: Dict,
                           event_ops: dict,
                           event_target_set: Set) -> bool:
    """Check if there is valid synchronization ensuring prev_node completes before next_node.

    Two synchronization mechanisms are checked:
    1. Tagged events: tagged_event_record on prev_stream paired with tagged_event_wait
       on next_stream (same tag, record after prev_node, wait before next_node).
    2. User record/wait: air.wait on next_stream before next_node, referencing an
       air.record on prev_stream after prev_node.
    """
    prev_stream = prev_node.meta.get('stream_label')
    next_stream = next_node.meta.get('stream_label')

    if prev_stream == next_stream:
        return True

    prev_idx = node_to_idx.get(prev_node, -1)
    next_idx = node_to_idx.get(next_node, -1)
    if prev_idx < 0 or next_idx < 0:
        return False

    search_start = min(prev_idx, next_idx)
    search_end = max(prev_idx, next_idx)

    # Phase 1: collect all event nodes in range (search_start, search_end) exclusive
    tagged_records = {}  # {tag: [(node_idx, stream), ...]}
    tagged_waits = {}    # {tag: [(node_idx, stream), ...]}
    record_nodes = {}    # {node: (node_idx, stream)}
    wait_nodes = []      # [(node_idx, wait_args, stream)]

    for node in all_nodes:
        if not _is_event_op(node, event_target_set):
            continue
        idx = node_to_idx.get(node, -1)
        if not (search_start < idx < search_end):
            continue

        stream = node.meta.get('stream_label')
        target = node.target

        if target == event_ops.get('tagged_record') and node.args:
            tagged_records.setdefault(node.args[0], []).append((idx, stream))
        elif target == event_ops.get('tagged_wait') and node.args:
            tagged_waits.setdefault(node.args[0], []).append((idx, stream))
        elif target == event_ops.get('record'):
            record_nodes[node] = (idx, stream)
        elif target == event_ops.get('wait'):
            wait_args = node.args[0] if node.args else []
            wait_nodes.append((idx, wait_args, stream))

    # Phase 2: match tagged event pairs (record on prev_stream, wait on next_stream)
    for tag, wait_list in tagged_waits.items():
        if tag not in tagged_records:
            continue
        for rec_idx, rec_stream in tagged_records[tag]:
            if rec_stream != prev_stream or rec_idx <= prev_idx:
                continue
            for wait_idx, wait_stream in wait_list:
                if wait_stream == next_stream and wait_idx < next_idx:
                    return True

    # Phase 3: match user air.record/air.wait pairs
    for wait_idx, wait_args, wait_stream in wait_nodes:
        if wait_stream != next_stream or wait_idx >= next_idx or not wait_args:
            continue
        for arg in wait_args:
            if not isinstance(arg, torch.fx.Node):
                continue
            # wait references a record node on prev_stream after prev_node
            if arg in record_nodes:
                rec_idx, rec_stream = record_nodes[arg]
                if rec_stream == prev_stream and rec_idx > prev_idx:
                    return True

    return False


def _check_stream_safety(input_nodes: List[torch.fx.Node],
                         gm: GraphModule,
                         node_to_idx: Dict) -> Tuple[bool, Optional[str]]:
    """Check if input nodes have safe stream configuration for cat optimization.

    Requirements:
    - Same stream: input nodes must be in cat argument order (sequential execution).
    - Cross-stream: valid event synchronization must exist between adjacent inputs.
    """
    # Verify stream_label is set on all input nodes
    for node in input_nodes:
        if 'stream_label' not in node.meta:
            return False, (f"Node {node.name} missing 'stream_label' in meta. "
                           f"Ensure add_stream_label_to_node_meta() is called before cat optimization.")

    streams = [node.meta.get('stream_label') for node in input_nodes]
    unique_streams = set(streams)

    # All inputs on the same stream: just verify they are in cat argument order
    if len(unique_streams) == 1:
        for i in range(len(input_nodes) - 1):
            curr_idx = node_to_idx.get(input_nodes[i], -1)
            next_idx = node_to_idx.get(input_nodes[i + 1], -1)
            if curr_idx < 0 or next_idx < 0 or curr_idx > next_idx:
                return False, "Same stream but input nodes not in cat argument order"
        return True, None

    # Cross-stream: need event synchronization between adjacent inputs
    event_ops, event_target_set = _get_event_ops()
    if not event_ops:
        return False, f"Cross-stream but event ops not available: streams={unique_streams}"

    input_indices = [node_to_idx[n] for n in input_nodes]
    min_idx, max_idx = min(input_indices), max(input_indices)
    all_nodes = list(gm.graph.nodes)[min_idx:max_idx + 1]

    if not any(_is_event_op(n, event_target_set) for n in all_nodes):
        return False, f"Cross-stream without any event sync nodes: streams={unique_streams}"

    # Check each adjacent pair has valid synchronization
    for i in range(len(input_nodes) - 1):
        prev_node = input_nodes[i]
        next_node = input_nodes[i + 1]
        prev_idx = node_to_idx.get(prev_node, -1)
        next_idx = node_to_idx.get(next_node, -1)
        if prev_idx < 0 or next_idx < 0:
            return False, f"Input node index not found: {prev_node.name} or {next_node.name}"

        range_start = min(prev_idx, next_idx)
        range_end = max(prev_idx, next_idx)
        nodes_in_range = [n for n in all_nodes
                          if range_start <= node_to_idx.get(n, -1) <= range_end]

        if not _has_cross_stream_sync(prev_node, next_node, nodes_in_range,
                                      node_to_idx, event_ops, event_target_set):
            return False, (f"No valid sync between {prev_node.name}(stream={streams[i]}) "
                           f"and {next_node.name}(stream={streams[i + 1]})")

    return True, None


def _validate_cat_node(cat_node: torch.fx.Node,
                       gm: GraphModule,
                       node_to_idx: Dict) -> Tuple[bool, Optional[str]]:
    """Validate if cat node can be optimized: dim=0, .out variant, shape compatible, stream safe."""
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

    return _check_stream_safety(tensors, gm, node_to_idx)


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
    # Merge original kwargs with 'out' parameter to preserve op-specific kwargs
    # (e.g. alpha for aten.add, negative_slope for leaky_relu, etc.)
    kwargs = dict(input_node.kwargs) if input_node.kwargs else {}
    kwargs['out'] = slice_node
    target = out_op if out_op is not None else input_node.target
    return gm.graph.call_function(target, args=input_node.args, kwargs=kwargs)


def optimize_cat_with_out_tensor(gm: GraphModule,
                                 example_inputs=None,
                                 config=None) -> GraphModule:
    """Optimize cat operations by pre-allocating output and using .out parameter.

    Should be called after apply_event_closure_with_multi_stream and apply_event_record
    so that all synchronization nodes are present for stream safety validation.
    """
    cat_nodes = [n for n in gm.graph.nodes
                 if n.op == 'call_function' and n.target == torch.ops.aten.cat.default]

    if not cat_nodes:
        return gm

    # Set stream labels for all nodes before stream safety check.
    from torchair._utils.graph_utils import add_stream_label_to_node_meta
    add_stream_label_to_node_meta(gm)

    logger.debug(f"[Cat Optimization] Found {len(cat_nodes)} cat node(s)")

    optimized_count = 0
    node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}

    for cat_node in cat_nodes:
        can_opt, reason = _validate_cat_node(cat_node, gm, node_to_idx)
        if not can_opt:
            logger.debug(f"Skip {cat_node.name}: {reason}")
            continue

        tensors = list(cat_node.args[0])
        output_meta = cat_node.meta['val']
        logger.info(f"Optimizing {cat_node.name} ({len(tensors)} inputs)")

        first_input = tensors[0]
        with gm.graph.inserting_before(first_input):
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

        offset = 0
        replacement_map = {}
        # Rebuild index after inserting output_tensor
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

        # Rebuild index after graph modifications for the next cat_node iteration
        node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}
        optimized_count += 1

    if optimized_count > 0:
        gm.graph.lint()
        gm.recompile()
        logger.info(f"Cat optimization: Optimized {optimized_count} cat node(s)")
    return gm
