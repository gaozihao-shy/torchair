import torch
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, ControlTensor, TensorSpec
from torchair._ge_concrete_graph import ge_apis as ge
from ._lib import lib

lib.define(
    """
    wait_tensor(Tensor src, Tensor dst) -> Tensor
    """
)


@torch.library.impl(lib, "wait_tensor", "Meta")
def kernel_meta(src: torch.Tensor,
                dst: torch.Tensor
):
    return dst


def kernel_impl(src: torch.Tensor,
                dst: torch.Tensor
):
    return ge.Identity(dst)


torch.library.impl(lib, "wait_tensor", "CPU")(kernel_impl)
torch.library.impl(lib, "wait_tensor", "PrivateUse1")(kernel_impl)


def _npu_wait_tensor(src: torch.Tensor,
                     dst: torch.Tensor
):
    return torch.ops.air.wait_tensor(src, dst)


@register_fx_node_ge_converter(torch.ops.air.wait_tensor.default)
def convert_wait_tensor(src: Tensor,
                        dst: Tensor,
                        meta_outputs: TensorSpec = None
):
    control = ControlTensor(src.node).controller
    identity = ge.Identity(dst)
    identity.node.input.append(control)
    return identity
