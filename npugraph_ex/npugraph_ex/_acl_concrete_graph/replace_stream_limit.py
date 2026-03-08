import torch
import torch_npu
from npugraph_ex.core.utils import logger

def set_tag_for_stream_limit(gm: torch.fx.GraphModule):
    SET_STREAM_LIMIT = torch_npu.npu.npu_config.set_stream_limit
    RESET_STREAM_LIMIT = torch_npu.npu.npu_config.reset_stream_limit
    NPU_STREAM = torch.npu.Stream
    CURRENT_STREAM = torch.npu.current_stream

    def _get_stream_info(stream_node):
        if stream_node.op != "call_function":
            return None
        example_value = stream_node.meta.get('example_value')
        if example_value is None:
            return None

        if stream_node.target == NPU_STREAM:
            tag = f"stream_{example_value.stream_id}_{example_value.device_index}_{example_value.device_type}"
            return (tag, example_value.stream_id, example_value.device_index, example_value.device_type)
        elif stream_node.target == CURRENT_STREAM:
            return ("current_stream", example_value.stream_id, example_value.device_index, example_value.device_type)
        return None

    graph = gm.graph

    for node in graph.nodes:
        if node.op != "call_function":
            continue
        if node.target == SET_STREAM_LIMIT:
            node.target = torch.ops.npu_define.set_stream_limit.default
            stream_node = node.args[0]
            info = _get_stream_info(stream_node)
            if info is not None:
                tag, sid, did, dtype = info
                node.args = (tag, sid, did, dtype, node.args[1], node.args[2])
        elif node.target == RESET_STREAM_LIMIT:
            node.target = torch.ops.npu_define.reset_stream_limit.default
            stream_node = node.args[0]
            info = _get_stream_info(stream_node)
            if info is not None:
                tag, sid, did, dtype = info
                node.args = (tag, sid, did, dtype)
    for node in graph.nodes:
        if node.target == CURRENT_STREAM:
            node.target = torch.ops.npu_define.current_stream.default

    logger.debug(f'after set_tag_for_stream_limit, graph is: {gm.graph}')
    return gm