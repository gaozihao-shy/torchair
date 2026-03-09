from torchair._ge_concrete_graph.ge_converter.converter_utils import *


@register_fx_node_ge_converter(torch.ops.npu.npu_mhc_sinkhorn.default)
def convert_npu_npu_mhc_sinkhorn_default(
        h_res: Tensor,
        *,
        eps: float = 1e-6,
        num_iters: int = 20,
        out_flag: int = 0,
        meta_outputs: TensorSpec = None
):
    '''NB: npu::npu_mhc_sinkhorn(Tensor h_res, *, float eps=1e-6, Symint num_iters=20, int out_flag=0) ->
        (Tensor, Tensor, Tensor)'''
    return ge.MhcSinkhorn(h_res=h_res, eps=eps, num_iters=num_iters, out_flag=out_flag)
