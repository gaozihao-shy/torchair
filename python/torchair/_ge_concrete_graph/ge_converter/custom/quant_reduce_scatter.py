from torchair._ge_concrete_graph.ge_converter.converter_utils import *
from torchair.ge._ge_graph import Tensor, TensorSpec, DataType, \
    torch_dtype_value_to_ge_type, torch_dtype_value_to_ge_proto_type, _ge_dtype_to_ge_proto_dtype


@register_fx_node_ge_converter(torch.ops.npu.npu_quant_reduce_scatter.default)
def convert_npu_quant_reduce_scatter(
    x: Tensor,
    scales: Tensor,
    hcom: str,
    world_size: int,
    reduce_op: Optional[str] = "sum",
    output_dtype: Optional[int] = None,
    x_dtype: Optional[int] = None,
    scales_dtype: Optional[int] = None,
    meta_outputs: TensorSpec = None
):
    """
    NB: npu_quant_reduce_scatter(Tensor x, Tensor scales, str hcom, int world_size, *,
                                 str? reduce_op='sum', int? output_dtype=None, int? x_dtype=None,
                                 int? scales_dtype=None) -> Tensor
    """
    if x_dtype is not None:
        x = ge.Bitcast(x, type=torch_dtype_value_to_ge_type(x_dtype))
        x.desc.dtype = torch_dtype_value_to_ge_proto_type(x_dtype)
    if scales_dtype is not None:
        scales = ge.Bitcast(scales, type=torch_dtype_value_to_ge_type(scales_dtype))
        scales.desc.dtype = torch_dtype_value_to_ge_proto_type(scales_dtype)
    if output_dtype is not None:
        output_dtype = torch_dtype_value_to_ge_type(output_dtype)
    return ge.QuantReduceScatter(x=x,
                                 scales=scales,
                                 group=hcom,
                                 world_size=world_size,
                                 reduce_op=reduce_op,
                                 output_dtype=output_dtype)
