from torchair._ge_concrete_graph.ge_converter.converter_utils import *


@register_fx_node_ge_converter(torch.ops.npu.npu_add_rms_norm_dynamic_quant_all_gather_qbmm.default)
def convert_npu_add_rms_norm_dynamic_quant_all_gather_qbmm(
    x1: Tensor,
    x2: Tensor,
    residual: Tensor,
    y: Tensor,
    gamma: Tensor,
    scale: Tensor,
    group: str,
    *,
    smooth_scale: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    world_size: int = 4,
    transpose_x2: bool = False,
    output_dtype: int = 0,
    residual_norm_mode: int = 0,
    meta_outputs: TensorSpec = None
):
    '''NB: npu::npu_add_rms_norm_dynamic_quant_all_gather_qbmm(Tensor x1, Tensor x2, Tensor residual, Tensor y,
    Tensor gamma, Tensor scale, str group, *, Tensor? smooth_scale=None, Tensor? bias=None, int world_size=4,
    bool transpose_x2=False, int output_dtype=-1, int residual_norm_mode=0) -> (Tensor, Tensor)'''

    return ge.AddRmsNormDynamicQuantAllGatherQbmm(x1=x1,
                                                  x2=x2,
                                                  residual=residual,
                                                  y=y,
                                                  gamma=gamma,
                                                  scale=scale,
                                                  smooth_scale=smooth_scale,
                                                  bias=bias,
                                                  group=group,
                                                  ranksize=world_size,
                                                  transpose_x2=transpose_x2,
                                                  dtype=output_dtype,
                                                  residual_norm_mode=residual_norm_mode)