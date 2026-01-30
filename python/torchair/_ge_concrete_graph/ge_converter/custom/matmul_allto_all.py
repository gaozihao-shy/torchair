from torchair._ge_concrete_graph.ge_converter.converter_utils import *


X_DTYPE_SUPPORT_LIST = {
    DataType.DT_FLOAT16,
    DataType.DT_BF16
}

@declare_supported(
    [
        Support(F16(28543, 3072),
                F16(3072, 9216),
                hcom="group",
                world_size=2,
                bias=None,
                all2all_axes=[-1, -2]),
    ]
)


@register_fx_node_ge_converter(torch.ops.npu.npu_matmul_all_to_all.default)
def convert_npu_matmul_all_to_all(
    x1: Tensor,
    x2: Tensor,
    hcom: str,
    world_size: int,
    bias: Optional[Tensor] = None,
    all2all_axes: Optional[List[int]] = [-1, -2],
    meta_outputs: TensorSpec = None
):
    
    '''NB: npu::npu_matmul_all_to_all(Tensor x1, Tensor x2, str hcom, int world_size, Tensor? bias=None, int[]? all2all_axes=[-1, -2]) -> Tensor'''
    x1_scale=None
    x2_scale=None
    comm_scale=None
    x1_offset=None
    x2_offset=None
    y_dtype_value=28
    x1_quant_mode=0
    x2_quant_mode=0
    comm_quant_mode=0
    comm_quant_dtype=28
    transpose_x1 = False
    transpose_x2 = False
    group_size=0

    check_dtype(x1, x2)

    return ge.MatmulAlltoAll(x1=x1,
                             x2=x2,
                             bias=bias,
                             x1_scale=x1_scale,
                             x2_scale=x2_scale,
                             comm_scale=comm_scale,
                             x1_offset=x1_offset,
                             x2_offset=x2_offset,
                             group=hcom,
                             world_size=world_size,
                             all2all_axes=all2all_axes,
                             y_dtype=y_dtype_value,
                             x1_quant_mode=x1_quant_mode,
                             x2_quant_mode=x2_quant_mode,
                             comm_quant_mode=comm_quant_mode,
                             comm_quant_dtype=comm_quant_dtype,
                             transpose_x1=transpose_x1,
                             transpose_x2=transpose_x2,
                             group_size=group_size)

def check_dtype(x1: Tensor, x2: Tensor):
    if x1.dtype not in X_DTYPE_SUPPORT_LIST:
        raise AssertionError(f"Type of x1:{x1.dtype} is error, x1 should be [DT_FLOAT16/DT_BF16].")
    if x2.dtype not in X_DTYPE_SUPPORT_LIST:
        raise AssertionError(f"Type of x2:{x2.dtype} is error, x2 should be [DT_FLOAT16/DT_BF16].")