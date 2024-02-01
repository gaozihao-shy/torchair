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

import torch
from torch import Generator, contiguous_format, inf, strided, SymInt
from torch.types import Device, Number, _bool, _complex, _device, _dtype, _float, _int, _layout, _qscheme, _size
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter, declare_supported
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec
from torchair.ge_concrete_graph.utils import dtype_promote, specific_op_input_layout, \
    specific_op_output_layout
from torchair.ge_concrete_graph.supported_declaration import F32, F16, Support


def npu_conv2d(input, weight, bias, stride, padding, dilation, groups):
    strides = [1, 1, stride[0], stride[1]]
    pads = [padding[0], padding[0], padding[1], padding[1]]
    dilations = [1, 1, dilation[0], dilation[1]]

    output = ge.Conv2D(input, weight, bias, None, strides=strides, pads=pads, dilations=dilations, groups=groups,
                       data_format="NCHW")
    specific_op_input_layout(output, indices=[0, 1, 2] if bias is not None else [0, 1], layout="NCHW")
    specific_op_output_layout(output, indices=0, layout="NCHW")
    return output


def npu_conv3d(x, weight, bias, stride, padding, dilation, groups):
    strides = [1, 1, stride[0], stride[1], stride[2]]
    pads = [padding[0], padding[0], padding[1], padding[1], padding[2], padding[2]]
    dilations = [1, 1, dilation[0], dilation[1], dilation[2]]

    output = ge.Conv3D(x, weight, bias, None, strides=strides, pads=pads, dilations=dilations, groups=groups,
                       data_format="NCDHW")
    if bias:
        specific_op_input_layout(output, indices=2, layout="ND")
    specific_op_input_layout(output, indices=[0, 1, 2] if bias is not None else [0, 1, 2], layout="NCDHW")
    specific_op_output_layout(output, indices=0, layout="NCDHW")
    return output


def slow_conv3d(x, weight, bias, stride, padding):
    strides = [1, 1, stride[0], stride[1], stride[2]]
    pads = [padding[0], padding[0], padding[1], padding[1], padding[2], padding[2]]
    dilations = [1, 1, 1, 1, 1]

    output = ge.Conv3D(x=x, filter=weight, bias=bias, offset_w=None, strides=strides, pads=pads, dilations=dilations,
                       data_format="NCDHW")
    if bias:
        specific_op_input_layout(output, indices=2, layout="ND")
    specific_op_input_layout(output, indices=[0, 1], layout="NCDHW")
    specific_op_output_layout(output, indices=0, layout="NCDHW")
    return output


def npu_convolution(x, weight, bias, stride, padding, dilation, groups, meta_outputs):
    dim = meta_outputs.rank
    if dim == 4 or dim == 3:
        return npu_conv2d(x, weight, bias, stride, padding, dilation, groups)
    elif dim == 5:
        if groups == 1 and (sum([d != 1 for d in dilation]) == 0):
            return slow_conv3d(x, weight, bias, stride, padding)
        else:
            return npu_conv3d(x, weight, bias, stride, padding, dilation, groups)


def conv_transpose2d_npu_output_size(x, weight, padding, output_padding, stride, dilation, groups):
    input_shape = ge.Shape(x)
    N = ge.Gather(input_shape, 0)
    H = ge.Gather(input_shape, 2)
    W = ge.Gather(input_shape, 3)

    weight_shape = ge.Shape(weight)
    Co = ge.Mul(ge.Gather(weight_shape, 1), groups)
    kernel_size_2 = ge.Gather(weight_shape, 2)
    kernel_size_3 = ge.Gather(weight_shape, 3)

    Ho_0 = ge.Mul(ge.Sub(H, 1), stride[0])
    Ho_1 = ge.Mul(dilation[0], ge.Sub(kernel_size_2, 1))
    Ho_2 = 1 - 2 * padding[0] + output_padding[0]
    Ho_3 = ge.Add(Ho_0, Ho_1)
    Ho = ge.Add(Ho_3, Ho_2)

    Wo_0 = ge.Mul(ge.Sub(W, 1), stride[1])
    Wo_1 = ge.Mul(dilation[1], ge.Sub(kernel_size_3, 1))
    Wo_2 = 1 - 2 * padding[1] + output_padding[1]
    Wo_3 = ge.Add(Wo_0, Wo_1)
    Wo = ge.Add(Wo_3, Wo_2)

    return ge.Pack([N, Co, Ho, Wo], N=4, axis=0)


def npu_conv_transpose2d(x, weight, bias, padding, output_padding, stride, dilation, groups):
    input_size = conv_transpose2d_npu_output_size(x, weight, padding, output_padding, stride, dilation, groups)
    strides = [1, 1, stride[0], stride[1]]
    pads = [padding[0], padding[0], padding[1], padding[1]]
    dilation = [1, 1, dilation[0], dilation[1]]
    output_padding = [0, 0, output_padding[0], output_padding[1]]

    output = ge.Conv2DTranspose(input_size=input_size, x=x, filter=weight, bias=bias, offset_w=None,
                                strides=strides, pads=pads, dilations=dilation, groups=groups, data_format="NCHW",
                                output_padding=output_padding)
    specific_op_input_layout(output, indices=[0, 3] if bias is not None else [0], layout="ND")
    specific_op_input_layout(output, indices=[1, 2], layout="NCHW")
    specific_op_output_layout(output, indices=0, layout="NCHW")
    return output


def conv_transpose3d_npu_output_size(x, weight, padding, output_padding, stride, dilation, groups):
    input_shape = ge.Shape(x)
    N = ge.Gather(input_shape, 0)
    D = ge.Gather(input_shape, 2)
    H = ge.Gather(input_shape, 3)
    W = ge.Gather(input_shape, 4)

    weight_shape = ge.Shape(weight)
    Co = ge.Mul(ge.Gather(weight_shape, 1), groups)
    kernel_size_2 = ge.Gather(weight_shape, 2)
    kernel_size_3 = ge.Gather(weight_shape, 3)
    kernel_size_4 = ge.Gather(weight_shape, 4)

    Do_0 = ge.Mul(ge.Sub(D, 1), stride[0])
    Do_1 = ge.Mul(dilation[0], ge.Sub(kernel_size_2, 1))
    Do_2 = 1 - 2 * padding[0] + output_padding[0]
    Do_3 = ge.Add(Do_0, Do_1)
    Do = ge.Add(Do_3, Do_2)

    Ho_0 = ge.Mul(ge.Sub(H, 1), stride[1])
    Ho_1 = ge.Mul(dilation[1], ge.Sub(kernel_size_3, 1))
    Ho_2 = 1 - 2 * padding[1] + output_padding[1]
    Ho_3 = ge.Add(Ho_0, Ho_1)
    Ho = ge.Add(Ho_3, Ho_2)

    Wo_0 = ge.Mul(ge.Sub(W, 1), stride[2])
    Wo_1 = ge.Mul(dilation[2], ge.Sub(kernel_size_4, 1))
    Wo_2 = 1 - 2 * padding[2] + output_padding[2]
    Wo_3 = ge.Add(Wo_0, Wo_1)
    Wo = ge.Add(Wo_3, Wo_2)
    return ge.Pack([N, Co, Do, Ho, Wo], N=5, axis=0)


def convolution_transpose3d_nocheck(x, weight, bias, padding, output_padding, stride, dilation, groups):
    input_size = conv_transpose3d_npu_output_size(x, weight, padding, output_padding, stride, dilation, groups)
    pads = [padding[0], padding[0], padding[1], padding[1], padding[2], padding[2]]
    output_padding = [0, 0, 0, 0, 0]
    strides = [1, 1, stride[0], stride[1], stride[2]]
    dilation = [1, 1, dilation[0], dilation[1], dilation[2]]
    output = ge.Conv3DTranspose(input_size=input_size, x=x, filter=weight, bias=bias, offset_w=None,
                                strides=strides, pads=pads, dilations=dilation, groups=groups, data_format="NCDHW",
                                output_padding=output_padding)
    specific_op_input_layout(output, indices=[0, 3] if bias is not None else [0], layout="ND")

    specific_op_input_layout(output, indices=1, layout="NCDHW")
    specific_op_input_layout(output, indices=2, layout="NCDHW")
    specific_op_output_layout(output, indices=0, layout="NCDHW")
    return output


def npu_convolution_transpose(x, weight, bias, padding, output_padding, stride, dilation, groups, meta_outputs):
    dim = meta_outputs.rank
    if dim == 4 or dim == 3:
        return npu_conv_transpose2d(x, weight, bias, padding, output_padding, stride, dilation, groups)
    elif dim == 5:
        raise NotImplementedError("torch.ConvTranspose3d ge_converter is not implemented!")


@declare_supported(
    [
        Support(F32(4, 7, 4, 4), F32(4, 7, 3, 3), None, stride=[1, 1], padding=[1, 1], dilation=[1, 1],
                transposed=False, groups=1, output_padding=[0, 0]),
        Support(F32(4, 3, 4, 4), F32(3, 3, 1, 1), None, stride=[1, 1], padding=[0, 0], dilation=[1, 1],
                transposed=False, groups=1, output_padding=[0, 0]),
        Support(F32(4, 7, 2, 2), F32(4, 7, 3, 3), F32(4), stride=[2, 2], padding=[1, 1], dilation=[1, 1],
                transposed=False, groups=1, output_padding=[0, 0]),
        Support(F32(4, 7, 4, 4), F32(4, 7, 3, 3), None, stride=[1, 1], padding=[2, 2], dilation=[2, 2],
                transposed=False, groups=1, output_padding=[0, 0]),
    ]
)
@register_fx_node_ge_converter(torch.ops.aten.convolution.default)
def conveter_aten_convolution_default(
        input: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        stride: List[int],
        padding: Union[List[int], Tensor],
        dilation: List[int],
        transposed: bool,
        output_padding: Union[List[int], Tensor],
        groups: int,
        meta_outputs: TensorSpec = None,
):
    """NB: aten::convolution(Tensor input, Tensor weight, Tensor? bias, int[] stride, SymInt[] padding, int[] dilation, bool transposed, SymInt[] output_padding, int groups) -> Tensor"""
    if isinstance(padding, Tensor):
        raise AssertionError("padding would be automatically cast to list.")
    if isinstance(output_padding, Tensor):
        raise AssertionError("output_padding would be automatically cast to list.")
    if bias is not None:
        bias = dtype_promote(bias, target_dtype=meta_outputs.dtype)
    x, weight = dtype_promote(input, weight, target_dtype=meta_outputs.dtype)

    input_is_3d = False
    if meta_outputs.rank == 3:
        input_is_3d = True
        stride.insert(0, 1)
        padding.insert(0, 0)
        dilation.insert(0, 1)
        output_padding.insert(0, 0)
        x = ge.Unsqueeze(x, axes=[2])
        weight = ge.Unsqueeze(weight, axes=[2])
    if not transposed:
        output = npu_convolution(x, weight, bias, stride, padding, dilation, groups, meta_outputs)
    else:
        output = npu_convolution_transpose(x, weight, bias, padding, output_padding, stride,
                                           dilation, groups, meta_outputs)

    if input_is_3d:
        output = ge.Squeeze(output, axis=[2])
    return output


@register_fx_node_ge_converter(torch.ops.aten.convolution.out)
def conveter_aten_convolution_out(
        input: Tensor,
        weight: Tensor,
        bias: Optional[Tensor],
        stride: List[int],
        padding: Union[List[int], Tensor],
        dilation: List[int],
        transposed: bool,
        output_padding: Union[List[int], Tensor],
        groups: int,
        *,
        out: Tensor = None,
        meta_outputs: TensorSpec = None
):
    """NB: aten::convolution.out(Tensor input, Tensor weight, Tensor? bias, int[] stride, SymInt[] padding, int[] dilation, bool transposed, SymInt[] output_padding, int groups, *, Tensor(a!) out) -> Tensor(a!)"""
    raise AssertionError(
        "torch.ops.aten.convolution.out is redundant before pytorch 2.1.0, might be supported in future version.")
