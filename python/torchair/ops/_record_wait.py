from typing import List
import torch
from torch.fx.node import has_side_effect
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, ControlTensor, DataType
from torchair._ge_concrete_graph import ge_apis as ge
from torchair.ge._ge_graph import next_unique_name
from ._lib import lib


lib.define("record(*, Device? device=None) -> Tensor")
has_side_effect(torch.ops.air.record.default)


def record_impl(*, device=None) -> Tensor:
    return torch.empty(0, device=device)

torch.library.impl(lib, "record", "CPU")(record_impl)
torch.library.impl(lib, "record", "PrivateUse1")(record_impl)
torch.library.impl(lib, "record", "BackendSelect")(record_impl)


@torch.library.impl(lib, "record", "Meta")
def record_meta(*, device=None):
    return torch.empty(0, device='meta')


lib.define("wait(Tensor[] x) -> ()")
has_side_effect(torch.ops.air.wait.default)
def wait_impl(tensors):
    return None


torch.library.impl(lib, "wait", "CPU")(wait_impl)
torch.library.impl(lib, "wait", "PrivateUse1")(wait_impl)
torch.library.impl(lib, "wait", "BackendSelect")(wait_impl)


@torch.library.impl(lib, "wait", "Meta")
def wait_meta(tensors):
    return None


def _wait(tensors):
    return torch.ops.air.wait(tensors)


def _record():
    return torch.ops.air.record()    


@register_fx_node_ge_converter(torch.ops.air.record.default)
def convert_record(*, device: torch.device = None):
    record = ge.Const(0, DataType.DT_INT32)
    record.node.name = next_unique_name(None, "record")
    return record


@register_fx_node_ge_converter(torch.ops.air.wait.default)
def convert_record(tensors: List[torch.tensor]):
    wait = ge.Const(0, DataType.DT_INT32)
    for tensor in tensors:
        control = ControlTensor(tensor.node).controller
        wait.node.input.append(control)
    wait.node.name = next_unique_name(None, "wait")    
    return wait