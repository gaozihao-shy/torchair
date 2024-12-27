import torch
from torch.fx.node import has_side_effect
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from ._lib import lib

lib.define(
    """
    stream_out(str stream_id) -> None
    """
)
has_side_effect(torch.ops.air.stream_out.default)


@torch.library.impl(lib, "stream_out", "Meta")
def kernel_meta(stream_id: str):
    pass


def kernel_impl(stream_id: str):
    pass


torch.library.impl(lib, "stream_out", "CPU")(kernel_impl)
torch.library.impl(lib, "stream_out", "PrivateUse1")(kernel_impl)


def _npu_stream_out(stream_id: str):
    return torch.ops.air.stream_out(stream_id)


@register_fx_node_ge_converter(torch.ops.air.stream_out.default)
def convert_stream_out(stream_id: str):
    return "0"
