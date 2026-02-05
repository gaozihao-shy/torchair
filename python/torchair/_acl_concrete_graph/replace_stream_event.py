import torch
import torchair
from torchair.ops import *
from torchair.core.utils import logger

def replace_stream_event_pass(gm: torch.fx.GraphModule):
    logger.debug(f'after dynamo out, graph is: {gm.graph}')
    event_str_map = {}
    new_stream_list = []
    current_stream_list = []

    graph = gm.graph
    for node in graph.nodes:
        if node.op == "call_function" and (node.target == torch.npu.Event
                                           or node.target == torch._dynamo.utils.get_user_object_from_id):
            torchair.ops.npu_create_tagged_event(node.name)
            event_str_map[node] = node.name
        if node.op == "call_method" and node.target == "record":
            node.target = torch.ops.air.tagged_event_record
            node.op = "call_function"
            node.args = (node.args[0].name,)
        if node.op == "call_method" and node.target == "wait":
            node.target = torch.ops.air.tagged_event_wait
            node.op = "call_function"
            node.args = (node.args[0].name,)
        if node.op == "call_function" and node.target == torchair.ops.record_stream:
            node.target = torch.ops.air.record_tagged_stream_
            node.args = (node.args[0], node.args[1].name,)

        if node.op == "call_function" and node.target == torch.npu.Stream:
            new_stream_list.append(node)
        if node.op == "call_function" and node.target == torch.npu.current_stream:
            current_stream_list.append(node)
        if node.op == "call_function" and node.target == torch.npu.set_stream:
            if node.args[0] in new_stream_list:
                node.target = torch.ops.air.scope_enter
                node.args = (["_user_stream_label", "_user_stream_priority"], [node.args[0].name, "0"])
            if node.args[0] in current_stream_list:
                node.target = torch.ops.air.scope_exit
                node.args = ()

    gm.recompile()
    logger.debug(f'after replace_stream_event, graph is: {gm.graph}')
    return gm