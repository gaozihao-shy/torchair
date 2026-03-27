from torchair._ge_concrete_graph.ge_converter.converter_utils import *


@declare_supported([
    Support(F16(8, 64)),
    Support(F16(16, 128)),
    Support(F16(2, 8, 64)),
])
@register_fx_node_ge_converter(torch.ops.npu.npu_add_rms_norm_dynamic_mx_quant.default)
def conveter_npu_add_rms_norm_dynamic_mx_quant_default(
    x1: Tensor,
    x2: Tensor,
    gamma: Tensor,
    beta: Optional[Tensor] = None,
    epsilon: float = 1e-6,
    scale_alg: int = 0,
    round_mode: str = "rint",
    dst_type: int = 296,
    meta_outputs: List[TensorSpec] = None
):
    """
    NB: aten::npu_add_rms_norm_dynamic_mx_quant(Tensor x1, Tensor x2, Tensor gamma, *, Tensor? beta=None, float epsilon=1e-6, int scale_alg=0, str round_mode="rint", int dst_type=296) -> (Tensor y, Tensor x_out, Tensor mxscale_out, Tensor rstd_out)
    """
    # 图模式：output_rstd 固定为 False
    output_rstd = False

    # dst_type 转换
    acl_dst_type = torch_dtype_value_to_ge_type(dst_type)

    # 调用 GE raw op
    y, x_out, mxscale_out, rstd_out = ge.AddRmsNormDynamicMxQuant(
        x1, x2, gamma, beta,
        epsilon=epsilon,
        scalealg=scale_alg,
        roundmode=round_mode,
        dsttype=acl_dst_type,
        outputrstd=output_rstd
    )

    # 设置输出 desc.dtype
    y.desc.dtype = torch_dtype_value_to_ge_proto_type(dst_type)
    x_out.desc.dtype = x1.desc.dtype
    mxscale_out.desc.dtype = ProtoDataType.DT_FLOAT8_E8M0
    rstd_out.desc.dtype = x1.desc.dtype

    # FP4 Bitcast 处理
    if dst_type == 296 or dst_type == 297:  # float4_e2m1fn_x2 or float4_e1m2fn_x2
        dim_num = x1.rank
        bit_shape = [1] * (dim_num - 1) + [2]
        div_x2 = ge.Cast(ge.Const(bit_shape), dst_type=DataType.DT_INT32)
        y_shape_int4 = ge.Shape(y)
        y_shape_uint8 = ge.Div(y_shape_int4, div_x2)
        y_shape_int4_2bit = ge.ConcatV2(
            [y_shape_uint8, ge.Cast(ge.Const([2]), dst_type=DataType.DT_INT32)],
            concat_dim=0, N=2
        )
        y = ge.Bitcast(ge.Reshape(y, y_shape_int4_2bit), type=DataType.DT_UINT8)
        return ge.Reshape(y, y_shape_uint8), x_out, mxscale_out, rstd_out
    else:
        return y, x_out, mxscale_out, rstd_out
