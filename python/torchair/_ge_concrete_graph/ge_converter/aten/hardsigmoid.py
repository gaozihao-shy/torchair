from torchair._ge_concrete_graph.ge_converter.import_utils import *


@declare_supported([
    Support(F32(2, 2)),
    Support(F16(2, 2)),
])
@register_fx_node_ge_converter(torch.ops.aten.hardsigmoid.default)
def conveter_aten_hardsigmoid_default(self: Tensor, meta_outputs: TensorSpec = None):
    """NB: aten::hardsigmoid(Tensor self) -> Tensor"""
    return ge.HardSigmoid(self)


@register_fx_node_ge_converter(torch.ops.aten.hardsigmoid.out)
def conveter_aten_hardsigmoid_out(
    self: Tensor, *, out: Tensor = None, meta_outputs: TensorSpec = None
):
    """NB: aten::hardsigmoid.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)"""
    raise RuntimeError("torch.ops.aten.hardsigmoid.out ge_converter is redundant before pytorch 2.1.0!")
