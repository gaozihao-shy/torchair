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
}

#endif  // ASCENDADAPTER2_CUSTOM_REG_OP_H
# This api is auto-generated from IR HcomReduceScatterV
@auto_convert_to_tensor([False, False, False, False], [False, False, False, True])
def HcomReduceScatterV(x: Tensor, recv_count: Tensor, send_counts: Tensor, send_displacements: Optional[Tensor], *, reduction: str, group: str, dependencies=[], node_name=None):
    """REG_OP(HcomReduceScatterV)\n
.INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT8}))\n
.INPUT(recv_count, TensorType({DT_INT64}))\n
.INPUT(send_counts, TensorType({DT_INT64}))\n
.OPTIONAL_INPUT(send_displacements, TensorType({DT_INT64}))\n
.OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT8}))\n
.REQUIRED_ATTR(reduction, String)\n
.REQUIRED_ATTR(group, String)\n
"""

    # process inputs
    inputs = {
        "x": x,
        "recv_count": recv_count,
        "send_counts": send_counts,
        "send_displacements": send_displacements,
    }

    # process attrs
    attrs = {
        "reduction": attr.Str(reduction),
        "group": attr.Str(group),
    }

    # process outputs
    outputs = [
    "y",
    ]

    return ge_op(
        op_type="HcomReduceScatterV",
        inputs=inputs,
        attrs=attrs,
        outputs=outputs,
        dependencies=dependencies,
        ir=IrDef("HcomReduceScatterV") \
        .input("x", "DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT8") \
        .input("recv_count", "DT_INT64") \
        .input("send_counts", "DT_INT64") \
        .optional_input("send_displacements", "DT_INT64") \
        .required_attr("reduction", attr.Str) \
        .required_attr("group", attr.Str) \
        .output("y" , "DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT16, DT_INT8")
    )

# This api is auto-generated from IR HcomAllGatherV
@auto_convert_to_tensor([False, False, False, False], [False, False, False, True])
def HcomAllGatherV(x: Tensor, send_count: Tensor, recv_counts: Tensor, recv_displacements: Optional[Tensor], *, group: str, dependencies=[], node_name=None):
    """REG_OP(HcomAllGatherV)\n
.INPUT(x, TensorType({DT_FLOAT, DT_INT32, DT_INT8, DT_INT16, DT_FLOAT16, DT_UINT8, DT_UINT16, DT_UINT32}))\n
.INPUT(send_count, TensorType({DT_INT64}))\n
.OUTPUT(y, TensorType({DT_FLOAT, DT_INT32, DT_INT8, DT_INT16, DT_FLOAT16, DT_UINT8, DT_UINT16, DT_UINT32}))\n
.INPUT(recv_counts, TensorType({DT_INT64}))\n
.OPTIONAL_INPUT(recv_displacements, TensorType({DT_INT64}))\n
.REQUIRED_ATTR(group, String)\n
"""

    # process inputs
    inputs = {
        "x": x,
        "send_count": send_count,
        "recv_counts": recv_counts,
        "recv_displacements": recv_displacements,
    }

    # process attrs
    attrs = {
        "group": attr.Str(group),
    }

    # process outputs
    outputs = [
    "y",
    ]

    return ge_op(
        op_type="HcomAllGatherV",
        inputs=inputs,
        attrs=attrs,
        outputs=outputs,
        dependencies=dependencies,
        ir=IrDef("HcomAllGatherV") \
        .input("x", "DT_FLOAT, DT_INT32, DT_INT8, DT_INT16, DT_FLOAT16, DT_UINT8, DT_UINT16, DT_UINT32") \
        .input("send_count", "DT_INT64") \
        .input("recv_counts", "DT_INT64") \
        .optional_input("recv_displacements", "DT_INT64") \
        .required_attr("group", attr.Str) \
        .output("y" , "DT_FLOAT, DT_INT32, DT_INT8, DT_INT16, DT_FLOAT16, DT_UINT8, DT_UINT16, DT_UINT32")
    )