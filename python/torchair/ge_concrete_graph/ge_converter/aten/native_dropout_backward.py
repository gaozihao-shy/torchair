from typing import (
    Any,
    Callable,
    ContextManager,
    Iterator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    overload,
)

import numpy as np
import torch
from torch import Generator, contiguous_format, inf, strided
from torch.types import Device, Number, SymInt, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec, DataType
from torchair.ge_concrete_graph.ge_graph import compat_as_bytes

# No testcase because the dtype and shape of input *mask* are different from cpu's.
@register_fx_node_ge_converter(torch.ops.aten.native_dropout_backward.default)
def conveter_aten_native_dropout_backward_default(
    grad_output: Tensor, mask: Tensor, scale: float, meta_outputs: TensorSpec = None
):
    """NB: aten::native_dropout_backward(Tensor grad_output, Tensor mask, float scale) -> Tensor"""
    dim_list = list(mask.node.input_desc[0].shape.dim)
    if len(dim_list) == 0:
        raise NotImplementedError("native_dropout_backward currently not support shape of input *mask* is []")
    numel = np.prod(np.array(dim_list)).item()
    new_size = int((numel + 128 - 1) / 128) * 128
    new_size = int(new_size / 8)
    mask.node.input_desc[0].dtype = DataType.DT_UINT8
    mask.node.input_desc[0].shape.Clear()
    mask.node.input_desc[0].shape.dim.append(new_size)
    mask.node.input_desc[0].attr["_meta"].s = compat_as_bytes(
            f"Tensor(dtype=torch.uint8, shape={torch.Size([new_size])})")
    
    mask.node.output_desc[0].dtype = DataType.DT_UINT8
    mask.node.output_desc[0].shape.Clear()
    mask.node.output_desc[0].shape.dim.append(new_size)
    mask.node.output_desc[0].attr["_meta"].s = compat_as_bytes(
            f"Tensor(dtype=torch.uint8, shape={torch.Size([new_size])})")

    # Different from torch_npu's implement, value of *scale* follows torch-cpu.
    retain = 1. / scale
    return ge.DropOutDoMask(grad_output, mask, retain)


@register_fx_node_ge_converter(torch.ops.aten.native_dropout_backward.out)
def conveter_aten_native_dropout_backward_out(
    grad_output: Tensor,
    mask: Tensor,
    scale: float,
    *,
    out: Tensor = None,
    meta_outputs: TensorSpec = None
):
    """NB: aten::native_dropout_backward.out(Tensor grad_output, Tensor mask, float scale, *, Tensor(a!) out) -> Tensor(a!)"""
    raise NotImplementedError("torch.ops.aten.native_dropout_backward.out ge_converter is not implemented!")
