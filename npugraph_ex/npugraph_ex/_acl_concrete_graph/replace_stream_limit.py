import torch
from torch.fx.node import has_side_effect
from npugraph_ex.core.utils import logger


lib = torch.library.Library("npu_define", "FRAGMENT")
if not hasattr(getattr(torch.ops, "npu_define"), "set_stream_limit"):
    lib.define("set_stream_limit(str user_stream_label, int stream_id, int device_index, int device_type, int cube_num, int vector_num) -> None")
has_side_effect(torch.ops.npu_define.set_stream_limit.default)
ori_npu_set_stream_limit = torch.npu.set_stream_limit


@torch.library.impl(lib, "set_stream_limit", "Meta")
def _set_stream_limit_meta(user_stream_label, stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    return None


@torch.library.impl(lib, "set_stream_limit", "CompositeExplicitAutograd")
def _set_stream_limit_impl(user_stream_label, stream_id, device_index, device_type, cube_num=-1, vector_num=-1):
    if cube_num == vector_num == -1:
        return
    import torch_npu
    stream = torch_npu.npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_set_stream_limit(stream, cube_num, vector_num)


def _patch_npu_set_stream_limit(stream, cube_num=-1, vector_num=-1):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_set_stream_limit(stream, cube_num, vector_num)
    return torch.ops.npu_define.set_stream_limit("current_stream", stream.stream_id, stream.device_index,
                                                 stream.device_type, cube_num, vector_num)


if not hasattr(getattr(torch.ops, "npu_define"), "reset_stream_limit"):
    lib.define("reset_stream_limit(str user_stream_label, int stream_id, int device_index, int device_type) -> None")
has_side_effect(torch.ops.npu_define.reset_stream_limit.default)
ori_npu_reset_stream_limit = torch.npu.reset_stream_limit


@torch.library.impl(lib, "reset_stream_limit", "Meta")
def _reset_stream_limit_meta(user_stream_label, stream_id, device_index, device_type):
    return None


@torch.library.impl(lib, "reset_stream_limit", "CompositeExplicitAutograd")
def _reset_stream_limit_impl(user_stream_label, stream_id, device_index, device_type):
    import torch_npu
    stream = torch_npu.npu.streams.Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)
    ori_npu_reset_stream_limit(stream)


def _patch_npu_reset_stream_limit(stream):
    if not torch.distributed._functional_collectives._are_we_tracing():
        return ori_npu_reset_stream_limit(stream)
    return torch.ops.npu_define.reset_stream_limit(stream.stream_id, stream.device_index, stream.device_type)


def set_tag_for_stream_limit(gm: torch.fx.GraphModule):
    import torch_npu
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

    logger.debug(f'after set_tag_for_stream_limit, graph is: {gm.graph}')
    return gm