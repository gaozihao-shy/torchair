import torch
from torch.fx.node import has_side_effect
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from ._lib import lib

lib.define(
    """
    stream_in(str stream_id) -> None
    """
)
has_side_effect(torch.ops.air.stream_in.default)


@torch.library.impl(lib, "stream_in", "Meta")
def kernel_meta(stream_id: str):
    pass


def kernel_impl(stream_id: str):
    pass


torch.library.impl(lib, "stream_in", "CPU")(kernel_impl)
torch.library.impl(lib, "stream_in", "PrivateUse1")(kernel_impl)


def _npu_stream_in(stream_id: str):
    return torch.ops.air.stream_in(stream_id)


@register_fx_node_ge_converter(torch.ops.air.stream_in.default)
def convert_stream_in(stream_id: str):
    return stream_id
