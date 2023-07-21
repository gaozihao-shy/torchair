import torch
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge_concrete_graph.fx2ge_converter import declare_supported
from torchair.ge_concrete_graph.supported_declaration import *
from torchair.ge_concrete_graph.utils import dtype_promote
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec
from torch import contiguous_format, Generator, inf, memory_format, strided
from torchair.ge_concrete_graph import ge_apis as ge
from typing import (
    Any,
    Callable,
    ContextManager,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    overload,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)
from torch.types import (
    _bool,
    _complex,
    _device,
    _dtype,
    _float,
    _int,
    _layout,
    _qscheme,
    _size,
    Device,
    Number,
    SymInt,
)

@declare_supported([
    Support(F32(2, 2), F32(2, 2), 0.),
    Support(F32(2, 2), F32(2, 2), 0.1),
    Support(F16(2, 2), F16(2, 2), 0.),
    Support(F16(2, 2), F16(2, 2), 0.1),
])
@register_fx_node_ge_converter(torch.ops.aten.threshold_backward.default)
def conveter_aten_threshold_backward_default(
        grad_output: Tensor,
        self: Tensor,
        threshold: Union[Number, Tensor],
        meta_outputs: Union[TensorSpec, List[TensorSpec]] = None):
    """ NB: aten::threshold_backward(Tensor grad_output, Tensor self, Scalar threshold) -> Tensor """
    self, grad_output = dtype_promote(self, grad_output, target_dtype = meta_outputs.dtype)

    # Suggest a high-performance implementation when threshold is euqal to zero.
    if threshold == 0.:
        return ge.ReluGrad(grad_output, self)
    
    return ge.ThresholdGradV2D(grad_output, self, threshold=threshold)


@register_fx_node_ge_converter(torch.ops.aten.threshold_backward.grad_input)
def conveter_aten_threshold_backward_grad_input(
        grad_output: Tensor,
        self: Tensor,
        threshold: Union[Number, Tensor],
        *,
        grad_input: Tensor = None,
        meta_outputs: Union[TensorSpec, List[TensorSpec]] = None):
    """ NB: aten::threshold_backward.grad_input(Tensor grad_output, Tensor self, Scalar threshold, *, Tensor(a!) grad_input) -> Tensor(a!) """
    raise NotImplementedError("torch.ops.aten.threshold_backward.grad_input ge converter is not implement!")


