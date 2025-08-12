from torchair._ge_concrete_graph.ge_converter.converter_utils import *
from typing import (
    Any, Callable, ContextManager, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TypeVar,
    Union, overload,
)

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec, torch_type_to_ge_type


@register_fx_node_ge_converter(torch.ops.prims.convert_element_type.default)
def conveter_prims_convert_element_type_default(
    a: Tensor, dtype: int, meta_outputs: TensorSpec = None
):
    """NB: prims::convert_element_type(Tensor a, ScalarType dtype) -> Tensor"""
    return ge.Cast(a, dst_type=torch_type_to_ge_type(dtype))
