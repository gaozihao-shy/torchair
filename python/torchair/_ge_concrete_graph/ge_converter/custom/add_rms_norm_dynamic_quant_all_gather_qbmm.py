from torchair._ge_concrete_graph.ge_converter.converter_utils import *


@register_fx_node_ge_converter(torch.ops.npu.npu_add_rms_norm_dynamic_quant_all_gather_qbmm.default)
def convert_npu_add_rms_norm_dynamic_quant_all_gather_qbmm(
    x1: Tensor,
    x2: Tensor,
    residual: Tensor,
    y: Tensor,
    gamma: Tensor,
    scale: Tensor,
    smooth_scale: Tensor,
    hcom: str,
    world_size: int,
    bias: Optional[Tensor] = None,
    transpose_x2: bool = False,
    dtype: int = 0,
    residual_norm_mode: int = 0,
    meta_outputs: TensorSpec = None
):
    '''NB: npu::npu_add_rms_norm_dynamic_quant_all_gather_qbmm(Tensor x1, Tensor x2, Tensor residual, Tensor y, Tensor gamma,
    Tensor scale, Tensor smooth_scale, str hcom, int world_size, *,Tensor? bias=None, bool transpose_x2=Flase, int? output_dtype=None,
    int? residual_norm_mode=None) -> (Tensor, Tensor)'''

    output_dtype = x1.dtype if dtype is None else torch_dtype_value_to_ge_type(dtype)
    return ge.AddRmsNormDynamicQuantAllGatherQbmm(x1,
                                                  x2,
                                                  residual,
                                                  y,
                                                  gamma,
                                                  scale,
                                                  smooth_scale,
                                                  bias,
                                                  group=hcom,
                                                  rank_size=world_size,
                                                  transpose_x2=transpose_x2,
                                                  dtype=output_dtype,
                                                  residual_norm_mode=residual_norm_mode)