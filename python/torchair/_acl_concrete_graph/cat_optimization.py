"""
Cat optimization: pre-allocate output and use .out parameter to eliminate cat operation.

Transforms cat([op1(x), op2(x)], dim=0) into:
  result = empty([total_size])
  op1(x, out=result[0:size1])
  op2(x, out=result[size1:])

Constraints: dim=0 only, requires .out variant, sequential execution.
Config: config.debug.aclgraph.enable_cat_optimization (default: True)
"""

import torch
from torch.fx import GraphModule
from torchair.core.utils import logger
from typing import List, Optional, Tuple, Any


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
    """Collect event nodes between prev_idx and next_idx."""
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
    """Check if valid cross-stream sync ensures prev_node completes before next_node."""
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
    """Check if events ensure input_nodes execute in cat argument order."""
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
    """Check if input nodes are in safe stream config: same stream in order, or cross-stream with events."""
    streams = [node.meta.get('stream_label') for node in input_nodes]
    unique_streams = set(streams)
    node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}
    
    if len(unique_streams) == 1:
        for i in range(len(input_nodes) - 1):
            curr_idx = node_to_idx.get(input_nodes[i], -1)
            next_idx = node_to_idx.get(input_nodes[i + 1], -1)
            if curr_idx < 0 or next_idx < 0 or curr_idx > next_idx:
                return False, "Same stream but input nodes not in cat argument order"
        return True, None
    
    event_ops = _get_event_ops()
    if not event_ops:
        return False, f"Cross-stream but event ops not available: streams={unique_streams}"
    
    input_indices = [node_to_idx[node] for node in input_nodes]
    min_idx, max_idx = min(input_indices), max(input_indices)
    nodes_between = list(gm.graph.nodes)[min_idx:max_idx + 1]
    
    if not any(_is_event_op(node, event_ops) for node in nodes_between):
        return False, f"Cross-stream without event sync: streams={unique_streams}"
    
    if not _check_event_pairing(nodes_between, node_to_idx, event_ops, input_nodes):
        return False, f"Cross-stream with unpaired or misordered events: streams={unique_streams}"
    
    return True, None


def _validate_cat_node(cat_node: torch.fx.Node, 
                       gm: GraphModule) -> Tuple[bool, Optional[str]]:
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
    
    return _check_stream_safety(tensors, gm)


def _create_slice_node(gm: GraphModule, output_tensor: torch.fx.Node, 
                       offset: int, size: int) -> torch.fx.Node:
    """Create slice node at dim=0."""
    return gm.graph.call_function(
        torch.ops.aten.slice.Tensor,
        args=(output_tensor, 0, offset, offset + size)
    )


def _create_out_op_node(gm: GraphModule, input_node: torch.fx.Node, 
                        slice_node: torch.fx.Node) -> torch.fx.Node:
    """Create op node with .out parameter."""
    out_op = _get_out_variant(input_node.target)
    if out_op is not None:
        return gm.graph.call_function(out_op, args=input_node.args, kwargs={'out': slice_node})
    kwargs = dict(input_node.kwargs) if input_node.kwargs else {}
    kwargs['out'] = slice_node
    return gm.graph.call_function(input_node.target, args=input_node.args, kwargs=kwargs)


def optimize_cat_with_out_tensor(gm: GraphModule, 
                                 example_inputs=None, 
                                 config=None) -> GraphModule:
    """Optimize cat operations by pre-allocating output and using .out parameter."""
    cat_nodes = [n for n in gm.graph.nodes 
                 if n.op == 'call_function' and n.target == torch.ops.aten.cat.default]
    
    if not cat_nodes:
        return gm
    
    logger.debug(f"[Cat Optimization] Found {len(cat_nodes)} cat node(s)")
    
    optimized_count = 0
    
    for cat_node in cat_nodes:
        can_opt, reason = _validate_cat_node(cat_node, gm)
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
        logger.info(f"Cat optimization: Optimized {optimized_count} cat node(s)")
    
    return gm
