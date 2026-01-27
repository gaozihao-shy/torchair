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
from typing import List, Optional, Tuple, Any, Union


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
    """Check if an operator supports .out variant."""
    # Check for explicit .out overload
    if _get_out_variant(op_target) is not None:
        return True
    
    # Check schema for out parameter
    if hasattr(op_target, '_schema'):
        return any(arg.name == 'out' and arg.kwarg_only 
                   for arg in op_target._schema.arguments)
    return False


def _check_stream_safety(input_nodes: List[torch.fx.Node], 
                         gm: GraphModule) -> Tuple[bool, Optional[str]]:
    """
    Check if input nodes are in a safe stream configuration for cat optimization.
    
    Safe configurations:
    1. All nodes on the same stream (or no stream label)
    2. Cross-stream with explicit event synchronization between nodes
    """
    streams = [node.meta.get('stream_label') for node in input_nodes]
    unique_streams = {s for s in streams if s is not None}
    
    # All on same stream (including all None)
    if len(unique_streams) <= 1:
        return True, None
    
    # Cross-stream: check for event synchronization
    node_to_idx = {node: idx for idx, node in enumerate(gm.graph.nodes)}
    input_indices = [node_to_idx[node] for node in input_nodes]
    min_idx, max_idx = min(input_indices), max(input_indices)
    
    event_keywords = ('event_record', 'event_wait', 'tagged_event')
    for node in list(gm.graph.nodes)[min_idx:max_idx + 1]:
        if node.op == 'call_function':
            target_str = str(node.target)
            if any(kw in target_str for kw in event_keywords):
                return True, None
    
    return False, f"Cross-stream without event sync: streams={unique_streams}"


def _validate_cat_node(cat_node: torch.fx.Node, 
                       gm: GraphModule) -> Tuple[bool, Optional[str]]:
    """
    Validate if a cat node can be optimized.
    
    Returns: (is_valid, reason_if_invalid)
    """
    if cat_node.target != torch.ops.aten.cat.default:
        return False, "Not aten.cat.default"
    
    if len(cat_node.args) < 1:
        return False, "Missing arguments"
    
    tensors = cat_node.args[0]
    dim = cat_node.args[1] if len(cat_node.args) >= 2 else cat_node.kwargs.get('dim', 0)
    
    if not isinstance(tensors, (list, tuple)) or len(tensors) < 2:
        return False, "Need at least 2 tensors"
    
    if dim != 0:
        return False, f"Only supports dim=0, got dim={dim}"
    
    if 'val' not in cat_node.meta:
        return False, "Missing output metadata"
    
    # Validate each input tensor
    for i, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.fx.Node):
            return False, f"Input {i} is not a node"
        
        if tensor.op not in ('call_function', 'call_method'):
            return False, f"Input {i} is not a function/method call"
        
        if 'val' not in tensor.meta:
            return False, f"Input {i} missing metadata"
        
        if not _has_out_variant(tensor.target):
            return False, f"Input {i} op {tensor.target} has no .out variant"
        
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
                       offset: int, size: int, ndim: int) -> torch.fx.Node:
    """Create a slice node for the output tensor."""
    if ndim == 1:
        return gm.graph.call_function(
            torch.ops.aten.slice.Tensor,
            args=(output_tensor, 0, offset, offset + size)
        )
    return gm.graph.call_function(
        torch.ops.aten.narrow.default,
        args=(output_tensor, 0, offset, size)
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
    """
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
        
        with gm.graph.inserting_before(cat_node):
            # Create pre-allocated output tensor (convert to serializable types)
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
            
            # Create slices and .out operations for each input
            offset = 0
            ndim = len(output_meta.shape)
            replacement_map = {}
            
            for input_node in tensors:
                input_meta = input_node.meta.get('val')
                if input_meta is None:
                    logger.warning(f"Input node {input_node.name} missing metadata")
                    continue
                
                size = _to_serializable(input_meta.shape[0])
                slice_node = _create_slice_node(gm, output_tensor, offset, size, ndim)
                new_node = _create_out_op_node(gm, input_node, slice_node)
                replacement_map[input_node] = new_node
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
