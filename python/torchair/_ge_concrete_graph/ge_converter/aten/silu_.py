from torchair._ge_concrete_graph.ge_converter.import_utils import *


@register_fx_node_ge_converter(torch.ops.aten.silu_.default)
def conveter_aten_silu__default(self: Tensor, meta_outputs: TensorSpec = None):
    """NB: aten::silu_(Tensor(a!) self) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.silu_.default ge_converter is not implemented!")
