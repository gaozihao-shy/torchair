import os
import torch
import torch.fx
import operator

from typing import Callable, Optional

aten = torch.ops.aten

def is_contiguous(node: torch.fx.Node):
    val = node.meta.get("val")
    if isinstance(val, torch._subclasses.fake_tensor.FakeTensor):
        return val.is_contiguous()
    else:
        return True

def is_view_ops(op: torch._ops.OpOverload) -> bool:
    return any(((a.alias_info is not None) and (not a.alias_info.is_write)) for a in op._schema.arguments)

def is_pointwise_use(
        user, is_pointwise_fn: Optional[Callable[[torch._ops.OpOverload], bool]] = None
) -> bool:
    from torch._inductor.utils import is_view

    if user.op == "output":
        return True
    if not user.op == "call_function":
        return False
    if not (isinstance(user.target, torch._ops.OpOverload) or user.target is operator.getitem):
        return False
    if is_view_ops(user.target):
        return False
    if user.target is operator.getitem or is_view(user.target):
        return all(is_pointwise_use(u, is_pointwise_fn) for u in user.users)
    return torch.Tag.pointwise in user.target.tags or (
        is_pointwise_fn is not None and is_pointwise_fn(user.target)
    )

def is_contiguous_input(node: torch.fx.Node) -> bool:
    for input_arg in node.args:
        if (isinstance(input_arg, torch.fx.Node)
            and is_contiguous(input_arg)):
            return True
    return False

def npu_post_pass(graph: torch.fx.Graph):
    from torch._inductor.lowering import fallbacks
    graph.print_tabular()
    for node in reversed(graph.nodes):
        contiguous_list = []
        if not is_contiguous(node):
            for user in node.users:
                if (
                    is_pointwise_use(user)
                    and user.target not in fallbacks
                    and (is_contiguous(user) or is_contiguous_input(user))
                    and user.target not in [aten.clone, aten.clone.default,]
                    and user.op != "output"
                ):
                    contiguous_list.append(user)

        if contiguous_list:
            with graph.inserting_after(node):
                copy_node = graph.call_function(aten.clone.default, (node,), {"memory_format": torch.contiguous_format})

            for user in contiguous_list:
                user.replace_input_with(node, copy_node)
    graph.print_tabular()

def make_clone_contiguous(graph: torch.fx.Graph):
    npu_post_pass(graph)
