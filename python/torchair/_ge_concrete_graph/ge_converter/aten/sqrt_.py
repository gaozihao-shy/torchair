from torchair._ge_concrete_graph.ge_converter.import_utils import *


@register_fx_node_ge_converter(torch.ops.aten.sqrt_.default)
def conveter_aten_sqrt__default(self: Tensor, meta_outputs: TensorSpec = None):
    """NB: aten::sqrt_(Tensor(a!) self) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.sqrt_.default ge_converter is not implemented!")
