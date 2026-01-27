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
"""

import torch
from torch.fx import GraphModule
from torchair.core.utils import logger
from typing import List, Optional, Tuple, Any


def _to_serializable(value: Any) -> Any:
    """
    Convert a value to a serializable form to avoid pickle issues.
    
    This handles SymInt, torch.device, and other objects that may contain
    WeakValueDictionary references.
    """
    if isinstance(value, torch.SymInt):
        # SymInt may contain tracing context references with WeakValueDictionary
        return int(value)
    elif isinstance(value, torch.SymFloat):
        return float(value)
    elif isinstance(value, torch.SymBool):
        return bool(value)
    elif isinstance(value, torch.device):
        return str(value)
    elif isinstance(value, (list, tuple)):
        converted = [_to_serializable(v) for v in value]
        return type(value)(converted)
    elif isinstance(value, torch.Size):
        return [_to_serializable(v) for v in value]
    return value


def _has_out_variant(op_target) -> bool:
    """
    Dynamically check if an operator supports .out variant.
    
    Returns True if the operator has either:
    1. An explicit .out overload in its overload packet
    2. A schema with 'out' keyword-only argument
    """
    if not hasattr(op_target, '_schema'):
        return False
    
    # Check schema for out parameter
    schema = op_target._schema
    for arg in schema.arguments:
        if arg.name == 'out' and arg.kwarg_only:
            return True
    
    # Check for explicit .out overload
    if hasattr(op_target, '_overloadpacket'):
        overload_packet = op_target._overloadpacket
        if hasattr(overload_packet, 'out'):
            return True
    
    return False


def _get_out_variant(op_target):
    """Get the .out variant of an operator if it exists."""
    if hasattr(op_target, '_overloadpacket'):
        overload_packet = op_target._overloadpacket
        if hasattr(overload_packet, 'out'):
            return overload_packet.out
    return None


def _check_stream_safety(input_nodes: List[torch.fx.Node], gm: GraphModule) -> Tuple[bool, Optional[str]]:
    """
    Check if input nodes are in a safe stream configuration for cat optimization.
    
    Returns:
        (is_safe, reason): is_safe is True if safe, reason explains why if not safe
    
    Safe configurations:
    1. All nodes on the same stream (or no stream label)
    2. Cross-stream with explicit event synchronization between nodes
    """
    streams = []
    for node in input_nodes:
        stream_label = node.meta.get('stream_label')
        streams.append(stream_label)
    
    # Case 1: All on same stream (including all None)
    unique_streams = set(s for s in streams if s is not None)
    if len(unique_streams) <= 1:
        return True, None
    
    # Case 2: Cross-stream - must have event synchronization
    # Build node index for ordering
    node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}
    input_indices = [node_to_idx[node] for node in input_nodes]
    
    # Check for event nodes between input nodes
    min_idx = min(input_indices)
    max_idx = max(input_indices)
    
    has_event_sync = False
    for node in list(gm.graph.nodes)[min_idx:max_idx+1]:
        if node.op == 'call_function':
            target_str = str(node.target)
            if any(kw in target_str for kw in ['event_record', 'event_wait', 'tagged_event']):
                has_event_sync = True
                break
    
    if not has_event_sync:
        return False, f"Cross-stream execution without event synchronization: streams={unique_streams}"
    
    return True, None


def _validate_cat_node(cat_node: torch.fx.Node, gm: GraphModule) -> Tuple[bool, Optional[str]]:
    """
    Validate if a cat node can be optimized.
    
    Returns: (is_valid, reason)
    """
    # Must be aten.cat.default
    if cat_node.target != torch.ops.aten.cat.default:
        return False, "Not aten.cat.default"
    
    if len(cat_node.args) < 1:
        return False, "Missing arguments"
    
    tensors = cat_node.args[0]
    dim = cat_node.args[1] if len(cat_node.args) >= 2 else cat_node.kwargs.get('dim', 0)
    
    # Must be list with at least 2 tensors
    if not isinstance(tensors, (list, tuple)) or len(tensors) < 2:
        return False, "Need at least 2 tensors"
    
    # Only support first-axis concatenation
    if dim != 0:
        return False, f"Only supports dim=0, got dim={dim}"
    
    # Check metadata
    if 'val' not in cat_node.meta:
        return False, "Missing metadata"
    
    # Validate each input tensor
    for i, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.fx.Node):
            return False, f"Input {i} is not a node"
        
        if tensor.op not in ('call_function', 'call_method'):
            return False, f"Input {i} is not a function/method call"
        
        if 'val' not in tensor.meta:
            return False, f"Input {i} missing metadata"
        
        # Check .out variant support
        if not _has_out_variant(tensor.target):
            return False, f"Input {i} op {tensor.target} has no .out variant"
        
        # Validate shape compatibility (all dims except dim=0 must match)
        if i > 0:
            prev_shape = tensors[i-1].meta['val'].shape
            curr_shape = tensor.meta['val'].shape
            if len(prev_shape) != len(curr_shape):
                return False, "Incompatible tensor ranks"
            for d in range(1, len(curr_shape)):
                if prev_shape[d] != curr_shape[d]:
                    return False, f"Shape mismatch on dim {d}"
    
    # Check stream safety
    is_safe, reason = _check_stream_safety(tensors, gm)
    if not is_safe:
        return False, reason
    
    return True, None


def optimize_cat_with_out_tensor(gm: GraphModule, example_inputs=None, config=None) -> GraphModule:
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
    """
    logger.debug(f"[Cat Optimization] Processing graph {id(gm)}")
    
    # Find all cat nodes
    cat_nodes = [n for n in gm.graph.nodes 
                 if n.op == 'call_function' and n.target == torch.ops.aten.cat.default]
    
    if not cat_nodes:
        return gm
    
    logger.debug(f"Found {len(cat_nodes)} cat node(s)")
    
    optimized_count = 0
    
    for cat_node in cat_nodes:
        # Check if can optimize
        can_opt, reason = _validate_cat_node(cat_node, gm)
        if not can_opt:
            logger.debug(f"Skip {cat_node.name}: {reason}")
            continue
        
        tensors = list(cat_node.args[0])
        output_meta = cat_node.meta.get('val')
        if output_meta is None:
            logger.debug(f"Skip {cat_node.name}: no output metadata")
            continue
        
        logger.info(f"Optimizing {cat_node.name} ({len(tensors)} inputs)")
        
        # Insert all new nodes before cat_node to maintain correct execution order
        with gm.graph.inserting_before(cat_node):
            # 1. Create pre-allocated output tensor
            # Convert all values to serializable form to avoid pickle issues with WeakValueDictionary
            # Shape may contain SymInt, device may contain weak references
            output_shape = _to_serializable(output_meta.shape)
            device_str = _to_serializable(getattr(output_meta, 'device', None))
            
            output_tensor = gm.graph.call_function(
                torch.ops.aten.empty.memory_format,
                args=(output_shape,),
                kwargs={
                    'dtype': output_meta.dtype,
                    'device': device_str,
                    'pin_memory': False,
                    'memory_format': None  # Use default, avoid potential serialization issues
                }
            )
            # Don't set meta - let recompile handle it to avoid pickle issues
            
            # 2. Create slices and .out operations for each input
            offset = 0
            replacement_map = {}
            
            for input_node in tensors:
                input_meta = input_node.meta.get('val')
                if input_meta is None:
                    logger.warning(f"Input node {input_node.name} missing metadata, skip")
                    continue
                
                # Convert SymInt to int for serialization
                input_size = _to_serializable(input_meta.shape[0])
                output_shape_len = len(output_meta.shape)
                
                # Create slice - convert offset and sizes to ensure serializable
                serializable_offset = _to_serializable(offset)
                serializable_end = _to_serializable(offset + input_size)
                
                if output_shape_len == 1:
                    slice_node = gm.graph.call_function(
                        torch.ops.aten.slice.Tensor,
                        args=(output_tensor, 0, serializable_offset, serializable_end)
                    )
                else:
                    slice_node = gm.graph.call_function(
                        torch.ops.aten.narrow.default,
                        args=(output_tensor, 0, serializable_offset, input_size)
                    )
                
                # Don't set meta - let recompile handle it
                
                # Get .out variant
                out_op = _get_out_variant(input_node.target)
                
                # Create new operation with .out parameter
                if out_op is not None:
                    new_node = gm.graph.call_function(
                        out_op,
                        args=input_node.args,
                        kwargs={'out': slice_node}
                    )
                else:
                    new_kwargs = dict(input_node.kwargs) if input_node.kwargs else {}
                    new_kwargs['out'] = slice_node
                    new_node = gm.graph.call_function(
                        input_node.target,
                        args=input_node.args,
                        kwargs=new_kwargs
                    )
                
                # Don't set meta - let recompile handle it
                
                replacement_map[input_node] = new_node
                
                offset += input_size
        
        # 3. Replace all uses
        for old_node, new_node in replacement_map.items():
            old_node.replace_all_uses_with(new_node)
        
        # Replace cat node with output tensor
        cat_node.replace_all_uses_with(output_tensor)
        
        # 4. Clean up old nodes
        nodes_to_delete = list(replacement_map.keys()) + [cat_node]
        for node in reversed(nodes_to_delete):
            if node in gm.graph.nodes:
                # Clear node meta to avoid keeping FakeTensor references
                if hasattr(node, 'meta'):
                    node.meta.clear()
                # Erase node only if no users
                if len(node.users) == 0:
                    gm.graph.erase_node(node)
        
        optimized_count += 1
    
    if optimized_count > 0:
        gm.graph.lint()
        gm.recompile()
        logger.info(f"Cat optimization: Optimized {optimized_count} cat node(s)")
    
    return gm

