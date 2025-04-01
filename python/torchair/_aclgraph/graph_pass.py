import torch
from torch.fx import GraphModule
from torch.fx.passes.reinplace import reinplace, _maybe_get_inplace_op


def in_place_optimization_pass(gm: GraphModule) -> GraphModule:
    """
    optimize：
    1. match pattern: out-place op + copy_ op
    2. replace to in-place op, removing unnessary copy
    """
    graph = gm.graph
    nodes_to_replace = []

    for node in graph.nodes:
        if (
                node.op == "call_function"
                and not node.target.overloadpacket.__name__.endswith("_")
                and len(node.users) == 1
        ):
            user_node = next(iter(node.users))
            if (
                    user_node.op == "call_function"
                    and user_node.target is torch.ops.aten.copy_.default
                    and len(user_node.args) >= 2
                    and user_node.args[1] == node
                    and user_node.args[0] in node.args
            ):
                nodes_to_replace.append((node, user_node))
    if not nodes_to_replace:
        return gm
    for src_node, copy_node in nodes_to_replace:
        inplace_op = _maybe_get_inplace_op(src_node.target)
        if inplace_op is None:
            continue
        copy_target = copy_node.args[0]

        self_index = src_node.args.index(copy_target)
        new_args = (copy_target,) + tuple(
            arg for idx, arg in enumerate(src_node.args) if idx != self_index
        )

        with graph.inserting_before(src_node):
            new_node = graph.call_function(inplace_op, new_args)

        copy_node.replace_all_uses_with(new_node)
        graph.erase_node(copy_node)
        graph.erase_node(src_node)
    gm.recompile()
    gm.graph.lint()
    return gm


def reinplace_pass(gm, *sample_inputs):
    gm = reinplace(gm, *sample_inputs)
    in_place_optimization_pass(gm)
    return gm
