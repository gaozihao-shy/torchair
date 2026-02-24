from torchair._ge_concrete_graph.ge_converter.converter_utils import register_fx_node_ge_converter


@register_fx_node_ge_converter(torch.ops.npu.npu_mhc_post.default)
def conveter_npu_mhc_post_default(
        x: Tensor,
        h_res: Tensor,
        h_out: Tensor,
        h_post: Tensor,
        meta_outputs: TensorSpec = None,
):
    return ge.MhcPost(x, h_res, h_out, h_post)
