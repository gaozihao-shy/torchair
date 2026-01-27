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
from typing import List, Optional, Tuple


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


def _create_output_slice(gm: GraphModule, output_tensor: torch.fx.Node, 
                         offset: int, size: int, meta) -> torch.fx.Node:
    """Create a slice/narrow view of the output tensor."""
    output_shape = output_tensor.meta['val'].shape
    
    with gm.graph.inserting_after(output_tensor):
        if len(output_shape) == 1:
            # 1D tensor: use slice
            slice_node = gm.graph.call_function(
                torch.ops.aten.slice.Tensor,
                args=(output_tensor, 0, offset, offset + size)
            )
        else:
            # Multi-dimensional: use narrow on first dimension
            slice_node = gm.graph.call_function(
                torch.ops.aten.narrow.default,
                args=(output_tensor, 0, offset, size)
            )
        
        slice_node.meta['val'] = meta
    
    return slice_node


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
    
    nodes_to_delete = []
    optimized_count = 0
    
    for cat_node in cat_nodes:
        # Check if can optimize
        can_opt, reason = _validate_cat_node(cat_node, gm)
        if not can_opt:
            logger.debug(f"Skip {cat_node.name}: {reason}")
            continue
        
        tensors = cat_node.args[0]
        output_meta = cat_node.meta['val']
        
        logger.info(f"Optimizing {cat_node.name} ({len(tensors)} inputs)")
        
        # Create pre-allocated output tensor
        with gm.graph.inserting_before(tensors[0]):
            output_tensor = gm.graph.call_function(
                torch.ops.aten.empty.memory_format,
                args=(list(output_meta.shape),),
                kwargs={
                    'dtype': output_meta.dtype,
                    'device': getattr(output_meta, 'device', None),
                    'pin_memory': False,
                    'memory_format': torch.contiguous_format
                }
            )
            output_tensor.meta['val'] = output_meta
        
        # Replace each input with .out variant
        offset = 0
        for input_node in tensors:
            input_meta = input_node.meta['val']
            input_size = input_meta.shape[0]
            
            # Create slice for this input
            slice_node = _create_output_slice(gm, output_tensor, offset, input_size, input_meta)
            
            # Get .out variant
            out_op = _get_out_variant(input_node.target)
            
            # Create new node with .out parameter
            with gm.graph.inserting_after(slice_node):
                if out_op is not None:
                    # Use explicit .out overload
                    new_node = gm.graph.call_function(
                        out_op,
                        args=input_node.args,
                        kwargs={'out': slice_node}
                    )
                else:
                    # Use out= kwarg
                    new_kwargs = dict(input_node.kwargs)
                    new_kwargs['out'] = slice_node
                    new_node = gm.graph.call_function(
                        input_node.target,
                        args=input_node.args,
                        kwargs=new_kwargs
                    )
                
                new_node.meta['val'] = input_meta
            
            # Replace old node with new one
            input_node.replace_all_uses_with(new_node)
            nodes_to_delete.append(input_node)
            
            offset += input_size
        
        # Replace cat with output tensor
        cat_node.replace_all_uses_with(output_tensor)
        nodes_to_delete.append(cat_node)
        optimized_count += 1
    
    # Clean up old nodes
    for node in nodes_to_delete:
        if node in gm.graph.nodes:
            gm.graph.erase_node(node)
    
    if optimized_count > 0:
        gm.graph.lint()
        gm.recompile()
        logger.info(f"Cat optimization: Optimized {optimized_count} cat node(s)")
    
    return gm

