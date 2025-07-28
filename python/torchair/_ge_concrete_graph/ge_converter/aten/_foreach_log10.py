from torchair._ge_concrete_graph.ge_converter.import_utils import *


@register_fx_node_ge_converter(torch.ops.aten._foreach_log10.default)
def conveter_aten__foreach_log10_default(self: List[Tensor], meta_outputs: List[TensorSpec] = None):
    return ge.ForeachLog10(self)
