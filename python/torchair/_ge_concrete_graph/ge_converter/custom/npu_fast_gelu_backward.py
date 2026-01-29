from torchair._ge_concrete_graph.ge_converter.converter_utils import *


@register_fx_node_ge_converter(torch.ops.npu.npu_fast_gelu_backward.default)
def conveter_npu_fast_gelu_backward_default(
    dy: Tensor, 
    x: Tensor,
    meta_outputs: TensorSpec = None,
):
    """NB: func: fast_gelu_backward(Tensor x) -> Tensor"""
    """
    Warning: kernel [fast_gelu_backward] is a out-of-place op, but it is supported by another in-place op cann.FastGeluGrad.
    This current usage may cause the input to be changed unexpectedly, 
    and the caller needs to pay attention to this feature.
    """

    return ge.FastGeluGrad(dy, x)
