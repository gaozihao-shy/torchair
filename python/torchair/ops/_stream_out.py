import torch
from torch.fx.node import has_side_effect
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph
from ._lib import lib

lib.define(
    """
    stream_out(str stream_tag) -> None
    """
)
has_side_effect(torch.ops.air.stream_out.default)


@torch.library.impl(lib, "stream_out", "Meta")
def kernel_meta(stream_tag: str):
    pass


def kernel_impl(stream_tag: str):
    pass


torch.library.impl(lib, "stream_out", "CPU")(kernel_impl)
torch.library.impl(lib, "stream_out", "PrivateUse1")(kernel_impl)


def _npu_stream_out(stream_tag: str):
    return torch.ops.air.stream_out(stream_tag)


@register_fx_node_ge_converter(torch.ops.air.stream_out.default)
def convert_stream_out(stream_tag: str):
    GeConcreteGraph.set_stream_tag(None)