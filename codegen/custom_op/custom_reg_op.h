#ifndef ASCENDADAPTER2_CUSTOM_REG_OP_H
#define ASCENDADAPTER2_CUSTOM_REG_OP_H
#include "graph/operator_reg.h"

namespace ge {
// REG_OP(Add)
//    .INPUT(x1, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_BF16, DT_INT16,
//                           DT_INT8, DT_UINT8, DT_DOUBLE, DT_COMPLEX128,
//                           DT_COMPLEX64, DT_STRING}))
//    .INPUT(x2, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_BF16, DT_INT16,
//                           DT_INT8, DT_UINT8, DT_DOUBLE, DT_COMPLEX128,
//                           DT_COMPLEX64, DT_STRING}))
//    .OUTPUT(y, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_BF16, DT_INT16,
//                           DT_INT8, DT_UINT8, DT_DOUBLE, DT_COMPLEX128,
//                           DT_COMPLEX64, DT_STRING}))
//    .OP_END_FACTORY_REG(Add)
REG_OP(AlltoAllMatmul)
    .INPUT(x1, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(x2, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OPTIONAL_INPUT(bias, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(x1_scale, TensorType({DT_FLOAT, DT_BF16, DT_FLOAT16}))
    .OPTIONAL_INPUT(x2_scale, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(comm_scale, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(x1_offset, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(x2_offset, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(all2all_out, TensorType({DT_BF16, DT_FLOAT16}))
    .REQUIRED_ATTR(group, String)
    .REQUIRED_ATTR(world_size, Int)
    .ATTR(all2all_axes, ListInt, {-2, -1})
    .ATTR(y_dtype, Int, 28)
    .ATTR(x1_quant_mode, Int, 0)
    .ATTR(x2_quant_mode, Int, 0)
    .ATTR(comm_quant_mode, Int, 0)
    .ATTR(x1_quant_dtype, Int, 28)
    .ATTR(comm_quant_dtype, Int, 28)
    .ATTR(transpose_x1, Bool, false)
    .ATTR(transpose_x2, Bool, false)
    .ATTR(group_size, Int, 0)
    .ATTR(alltoall_out_flag, Bool, true)
    .OP_END_FACTORY_REG(AlltoAllMatmul)
}

#endif  // ASCENDADAPTER2_CUSTOM_REG_OP_H
