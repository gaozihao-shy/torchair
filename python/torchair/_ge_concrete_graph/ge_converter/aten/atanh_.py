from torchair._ge_concrete_graph.ge_converter.import_utils import *


@register_fx_node_ge_converter(torch.ops.aten.atanh_.default)
def conveter_aten_atanh__default(self: Tensor, meta_outputs: TensorSpec = None):
    """NB: aten::atanh_(Tensor(a!) self) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.atanh_.default ge_converter is not implemented!")
