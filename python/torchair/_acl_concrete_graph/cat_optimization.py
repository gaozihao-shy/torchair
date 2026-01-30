"""
Cat optimization pass: optimize concat operations by using out tensor parameter.

This pass optimizes concatenation operations by pre-allocating the output tensor
and directing upstream operators to write directly into the pre-allocated memory
slices, eliminating the need for explicit concatenation and reducing memory copies.

Key constraints:
1. Only supports first-axis concatenation (dim=0)
2. Requires sequential execution (cross-stream needs event synchronization)
3. Upstream operators must support .out variant
4. Must be executed in order to avoid data corruption
5. Only supports base format tensors (NCHW, NHWC, ND, NCDHW), private format
   tensors (e.g., NC1HWC0, FRACTAL_Z) are skipped because slice operation
   on private format may have incorrect semantics due to different memory layout
"""

import torch
from torch.fx import GraphModule, Interpreter
from torchair.core.utils import logger
from typing import List, Optional, Tuple, Any, Union

from torchair._acl_concrete_graph.utils import is_op_input_base_format


def _propagate_real_tensors(gm: GraphModule, example_inputs: Tuple[Any, ...]) -> None:
    """
    Run graph with real inputs and store outputs to node.meta['real_result'].
    
    This allows checking NPU tensor format during optimization validation.
    """
    class RealTensorPropagator(Interpreter):
        def run_node(self, n: torch.fx.Node) -> Any:
            result = super().run_node(n)
            n.meta['real_result'] = result
            return result
    
    try:
        RealTensorPropagator(gm).run(*example_inputs)
    except Exception as e:
        logger.debug(f"Failed to propagate real tensors: {e}")


def _to_serializable(value: Any) -> Any:
    """
    Convert a value to a serializable form to avoid pickle issues.
    
    Handles SymInt, SymFloat, SymBool, torch.device, and nested containers
    that may contain WeakValueDictionary references in tracing context.
    """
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
    """
    Get the .out variant of an operator if it exists.
    
    Returns the .out overload function, or None if not available.
    """
    if hasattr(op_target, '_overloadpacket'):
        return getattr(op_target._overloadpacket, 'out', None)
    return None


def _has_out_variant(op_target) -> bool:
    """
    Check if an operator supports .out variant.
    """
    # Check for explicit .out overload
    if _get_out_variant(op_target) is not None:
        return True

    return False


def _get_event_ops():
    """Get available event operation targets."""
    if not hasattr(torch.ops, 'air'):
        return {}
    
    air_ops = torch.ops.air
    ops = {}
    for name, key in [('record', 'record'), ('wait', 'wait'),
                      ('tagged_event_record', 'tagged_record'),
                      ('tagged_event_wait', 'tagged_wait')]:
        if hasattr(air_ops, name):
            ops[key] = getattr(air_ops, name).default
    return ops


def _is_event_op(node: torch.fx.Node, event_ops: dict) -> bool:
    """Check if a node is an event synchronization operation."""
    return (node.op == 'call_function' and 
            event_ops and 
            node.target in event_ops.values())


def _collect_event_nodes(nodes_between: List[torch.fx.Node], 
                         node_to_idx: dict, event_ops: dict,
                         prev_idx: int, next_idx: int) -> Tuple[dict, List, dict, dict]:
    """
    Collect event nodes between prev_idx and next_idx.
    
    Returns:
        record_nodes: dict mapping record_node -> (idx, stream)
        wait_nodes: list of (node, idx, args, stream) tuples
        tagged_records: dict mapping tag -> (node, idx, stream)
        tagged_waits: dict mapping tag -> list of (node, idx, stream) tuples
    """
    record_nodes = {}
    wait_nodes = []
    tagged_records = {}
    tagged_waits = {}
    
    for node in nodes_between:
        if not _is_event_op(node, event_ops):
            continue
        
        node_idx = node_to_idx.get(node, -1)
        if not (prev_idx < node_idx < next_idx):
            continue
        
        node_stream = node.meta.get('stream_label')
        target = node.target
        
        if target == event_ops.get('tagged_record') and node.args:
            tagged_records[node.args[0]] = (node, node_idx, node_stream)
        elif target == event_ops.get('tagged_wait') and node.args:
            tag = node.args[0]
            tagged_waits.setdefault(tag, []).append((node, node_idx, node_stream))
        elif target == event_ops.get('record'):
            record_nodes[node] = (node_idx, node_stream)
        elif target == event_ops.get('wait'):
            wait_args = node.args[0] if node.args else []
            wait_nodes.append((node, node_idx, wait_args, node_stream))
    
    return record_nodes, wait_nodes, tagged_records, tagged_waits


def _has_cross_stream_sync(prev_node: torch.fx.Node, 
                           next_node: torch.fx.Node,
                           nodes_between: List[torch.fx.Node],
                           node_to_idx: dict,
                           event_ops: dict) -> bool:
    """
    Check if there's valid cross-stream synchronization ensuring prev_node completes before next_node.
    
    Returns True if:
    1. Tagged event: record on prev_stream after prev_node, wait on next_stream before next_node
    2. Regular wait: wait on next_stream (before next_node) waiting for prev_node or record on prev_stream
    """
    prev_stream = prev_node.meta.get('stream_label')
    next_stream = next_node.meta.get('stream_label')
    
    if prev_stream == next_stream:
        return True
    
    prev_idx = node_to_idx.get(prev_node, -1)
    next_idx = node_to_idx.get(next_node, -1)
    if prev_idx < 0 or next_idx < 0:
        return False
    
    record_nodes, wait_nodes, tagged_records, tagged_waits = _collect_event_nodes(
        nodes_between, node_to_idx, event_ops, prev_idx, next_idx)
    
    # Check tagged event: record on prev_stream after prev_node, wait on next_stream before next_node
    for tag, wait_list in tagged_waits.items():
        if tag not in tagged_records:
            continue
        _, record_idx, record_stream = tagged_records[tag]
        for _, wait_idx, wait_stream in wait_list:
            if (record_stream == prev_stream and wait_stream == next_stream and
                record_idx > prev_idx and wait_idx < next_idx):
                return True
    
    # Check regular wait: wait on next_stream (before next_node) waiting for prev_node or record
    for _, wait_idx, wait_args, wait_stream in wait_nodes:
        if wait_stream != next_stream or wait_idx >= next_idx or not wait_args:
            continue
        
        for arg in wait_args:
            if not isinstance(arg, torch.fx.Node):
                continue
            if arg == prev_node:
                return True
            if arg in record_nodes:
                record_idx, record_stream = record_nodes[arg]
                if record_stream == prev_stream and record_idx > prev_idx:
                    return True
    
    return False


def _check_event_pairing(nodes_between: List[torch.fx.Node], 
                         node_to_idx: dict,
                         event_ops: dict,
                         input_nodes: List[torch.fx.Node]) -> bool:
    """
    Check if event operations ensure input_nodes execute in cat argument order.
    
    For each adjacent pair of input_nodes, if they're on different streams,
    verify there's cross-stream synchronization between them.
    
    Returns True if all adjacent pairs have proper synchronization.
    """
    if not event_ops:
        return False
    
    # Check each adjacent pair of input_nodes to ensure execution order
    for i in range(len(input_nodes) - 1):
        prev_node = input_nodes[i]
        next_node = input_nodes[i + 1]
        prev_idx = node_to_idx.get(prev_node, -1)
        next_idx = node_to_idx.get(next_node, -1)
        
        if prev_idx < 0 or next_idx < 0:
            return False
        
        # Get all nodes between prev and next from the full graph
        all_nodes_between = [n for n in nodes_between 
                            if prev_idx < node_to_idx.get(n, -1) < next_idx]
        
        # Check cross-stream synchronization
        if not _has_cross_stream_sync(prev_node, next_node, all_nodes_between, 
                                      node_to_idx, event_ops):
            return False
    
    return True


def _check_stream_safety(input_nodes: List[torch.fx.Node], 
                         gm: GraphModule) -> Tuple[bool, Optional[str]]:
    """
    Check if input nodes are in a safe stream configuration for cat optimization.
    
    Safe configurations:
    1. All nodes on the same stream AND in cat argument order (to avoid padding issues)
    2. Cross-stream with explicit event synchronization between nodes
    
    For same-stream cases, we verify that:
    - Nodes appear in the graph in the same order as cat arguments
    - This ensures earlier nodes' padding won't corrupt later nodes' data
    
    For cross-stream cases, we verify that:
    - Event operations exist between input nodes
    - Events are properly paired (record/wait or tagged_event_record/wait)
    - Event order is correct (record before wait)
    """
    streams = [node.meta.get('stream_label') for node in input_nodes]
    unique_streams = set(streams)  # Include None (default stream) as a distinct stream
    
    # Build node index map for order checking
    node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}
    
    # All on same stream: check if nodes are in cat argument order
    if len(unique_streams) == 1:
        for i in range(len(input_nodes) - 1):
            curr_idx = node_to_idx.get(input_nodes[i], -1)
            next_idx = node_to_idx.get(input_nodes[i + 1], -1)
            if curr_idx < 0 or next_idx < 0 or curr_idx > next_idx:
                return False, "Same stream but input nodes not in cat argument order"
        return True, None
    
    # Cross-stream: check for event synchronization
    event_ops = _get_event_ops()
    if not event_ops:
        return False, f"Cross-stream but event ops not available: streams={unique_streams}"
    
    input_indices = [node_to_idx[node] for node in input_nodes]
    min_idx, max_idx = min(input_indices), max(input_indices)
    
    # Get all nodes between input nodes
    nodes_between = list(gm.graph.nodes)[min_idx:max_idx + 1]
    
    # Check for event operations between input nodes
    has_event_sync = any(_is_event_op(node, event_ops) for node in nodes_between)
    
    if not has_event_sync:
        return False, f"Cross-stream without event sync: streams={unique_streams}"
    
    # Verify event pairing and ordering
    if not _check_event_pairing(nodes_between, node_to_idx, event_ops, input_nodes):
        return False, f"Cross-stream with unpaired or misordered events: streams={unique_streams}"
    
    return True, None


def _validate_cat_node(cat_node: torch.fx.Node, 
                       gm: GraphModule) -> Tuple[bool, Optional[str]]:
    """
    Validate if a cat node can be optimized.
    """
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
    
    # Validate each input tensor
    for i, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.fx.Node):
            return False, f"Input {i} is not a node"
        
        if tensor.op != 'call_function':
            return False, f"Input {i} is not a function call"
        
        if 'val' not in tensor.meta:
            return False, f"Input {i} missing metadata"
        
        if not _has_out_variant(tensor.target):
            return False, f"Input {i} op {tensor.target} has no .out variant"
        
        # Check if input tensor has private format using real tensor from real_result
        # Private format tensors have different memory layout, slice operation may not work correctly
        if 'real_result' in tensor.meta:
            real_tensor = tensor.meta['real_result']
            if isinstance(real_tensor, torch.Tensor) and not is_op_input_base_format(real_tensor):
                return False, f"Input {i} has private format, slice may not work correctly"
        
        # Validate shape compatibility (dims except dim=0 must match)
        if i > 0:
            prev_shape = tensors[i - 1].meta['val'].shape
            curr_shape = tensor.meta['val'].shape
            if len(prev_shape) != len(curr_shape):
                return False, "Incompatible tensor ranks"
            if any(prev_shape[d] != curr_shape[d] for d in range(1, len(curr_shape))):
                return False, "Shape mismatch on non-concat dimensions"
    
    return _check_stream_safety(tensors, gm)


def _create_slice_node(gm: GraphModule, output_tensor: torch.fx.Node, 
                       offset: int, size: int) -> torch.fx.Node:
    """Create a slice node for the output tensor at dim=0."""
    return gm.graph.call_function(
        torch.ops.aten.slice.Tensor,
        args=(output_tensor, 0, offset, offset + size)
    )


def _create_out_op_node(gm: GraphModule, input_node: torch.fx.Node, 
                        slice_node: torch.fx.Node) -> torch.fx.Node:
    """Create a new operation node with .out parameter."""
    out_op = _get_out_variant(input_node.target)
    
    if out_op is not None:
        return gm.graph.call_function(out_op, args=input_node.args, kwargs={'out': slice_node})
    
    new_kwargs = dict(input_node.kwargs) if input_node.kwargs else {}
    new_kwargs['out'] = slice_node
    return gm.graph.call_function(input_node.target, args=input_node.args, kwargs=new_kwargs)


def optimize_cat_with_out_tensor(gm: GraphModule, 
                                 example_inputs=None, 
                                 config=None) -> GraphModule:
    """
    Optimize cat operations by using .out parameter to avoid memory copy.
    
    Transforms:
        out1 = op1(x)
        out2 = op2(x)
        result = cat([out1, out2], dim=0)
    
    Into:
        result = empty([total_size])
        op1(x, out=result[0:size1])
        op2(x, out=result[size1:])
    
    This eliminates the cat operation and its associated memory copy.
    
    Args:
        gm: The GraphModule to optimize
        example_inputs: Real input tensors used to check private format.
                        If provided, uses _FunctionalizationMetadataProp to propagate
                        real tensor values and check their NPU format.
        config: Optional configuration
    """
    cat_nodes = [n for n in gm.graph.nodes 
                 if n.op == 'call_function' and n.target == torch.ops.aten.cat.default]
    
    if not cat_nodes:
        return gm
    
    logger.debug(f"[Cat Optimization] Found {len(cat_nodes)} cat node(s)")
    
    # Propagate real tensor values to node.meta['real_result'] for private format checking
    if example_inputs is not None:
        _propagate_real_tensors(gm, example_inputs)
    
    optimized_count = 0
    
    for cat_node in cat_nodes:
        can_opt, reason = _validate_cat_node(cat_node, gm)
        if not can_opt:
            logger.debug(f"Skip {cat_node.name}: {reason}")
            continue
        
        tensors = list(cat_node.args[0])
        output_meta = cat_node.meta['val']
        
        logger.info(f"Optimizing {cat_node.name} ({len(tensors)} inputs)")
        
        # Create pre-allocated output tensor before first input_node to maintain order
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
        
        # Create slices and .out operations for each input, maintaining execution order
        offset = 0
        replacement_map = {}
        node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}
        output_idx = node_to_idx.get(output_tensor, -1)
        
        for i, input_node in enumerate(tensors):
            input_meta = input_node.meta.get('val')
            if input_meta is None:
                logger.warning(f"Input node {input_node.name} missing metadata")
                continue
            
            # Determine insertion point to maintain execution order
            # Always insert after input_node to preserve dependency relationships
            # The input_node already depends on any preceding events/nodes
            insert_after = input_node
            
            # Ensure insert_after is after output_tensor (slice_node depends on output_tensor)
            insert_idx = node_to_idx.get(insert_after, -1)
            if insert_idx >= 0 and output_idx >= 0 and insert_idx < output_idx:
                insert_after = output_tensor
            
            # Insert slice and out operation after insert_after to maintain order
            # This ensures: out_op executes after input_node, preserving cross-stream sync
            # Note: Must use separate inserting_after blocks to ensure correct order:
            # slice_node must be inserted first, then out_op_node after slice_node
            size = _to_serializable(input_meta.shape[0])
            with gm.graph.inserting_after(insert_after):
                slice_node = _create_slice_node(gm, output_tensor, offset, size)
            with gm.graph.inserting_after(slice_node):
                out_op_node = _create_out_op_node(gm, input_node, slice_node)
            replacement_map[input_node] = out_op_node
            offset += size
        
        # Replace uses and clean up
        for old_node, new_node in replacement_map.items():
            old_node.replace_all_uses_with(new_node)
        cat_node.replace_all_uses_with(output_tensor)
        
        # Remove old nodes in reverse order
        for node in reversed(list(replacement_map.keys()) + [cat_node]):
            if node in gm.graph.nodes and len(node.users) == 0:
                node.meta.clear()
                gm.graph.erase_node(node)
        
        optimized_count += 1
    
    if optimized_count > 0:
        gm.graph.lint()
        gm.recompile()
        logger.info(f"Cat optimization: Optimized {optimized_count} cat node(s)")
    
    return gm
