from torchair._ge_concrete_graph.ge_converter.import_utils import *

@register_fx_node_ge_converter(torch.ops.aten._foreach_acos.default)
def conveter_aten__foreach_acos_default(self: List[Tensor], meta_outputs: List[TensorSpec] = None):
    return ge.ForeachACos(x=self)
