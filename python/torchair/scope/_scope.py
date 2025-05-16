from typing import List
import torch
from torch.fx.node import has_side_effect
from ._lib import lib
from ._scope_attr import scope_enter, scope_exit
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec, ControlTensor, DataType


lib.define(
    """
    scope_enter(str[] keys, str[] values) -> None
    """
)
has_side_effect(torch.ops.air.scope_enter.default)


@torch.library.impl(lib, "scope_enter", "Meta")
def kernel_meta(keys: List[str], values: List[str]):
    return


def scope_enter_kernel_impl(keys: List[str], values: List[str]):
    scope_enter(keys, values)


torch.library.impl(lib, "scope_enter", "CompositeExplicitAutograd")(scope_enter_kernel_impl)


def _npu_scope_enter(attrs):
    keys, values = zip(*attrs)
    keys, values = list(keys), list(values)
    return torch.ops.air.scope_enter(keys, values)


lib.define(
    """
    scope_exit() -> None
    """
)
has_side_effect(torch.ops.air.scope_exit.default)


@torch.library.impl(lib, "scope_exit", "Meta")
def kernel_meta():
    return


def scope_exit_kernel_impl():
    scope_exit()


torch.library.impl(lib, "scope_exit", "CompositeExplicitAutograd")(scope_exit_kernel_impl)

def _npu_scope_exit():
    return torch.ops.air.scope_exit()


@register_fx_node_ge_converter(torch.ops.air.scope_enter.default)
def convert_event_scope_enter(keys: List[str], values: List[str],
                         meta_outputs: List[TensorSpec] = None):
    scope_enter(keys, values)


@register_fx_node_ge_converter(torch.ops.air.scope_exit.default)
def convert_event_scope_exit(meta_outputs: List[TensorSpec] = None):
    scope_exit()