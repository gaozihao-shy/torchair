#ifndef _AST_OP_H_
#define _AST_OP_H_

#include "tensor.h"

namespace ascend {

Tensor Transpose(const Tensor &operand, std::vector<int> transposeShape);
Tensor Cast(const Tensor &operand, DataType newDataType);
Tensor Cast_new(const Tensor &operand, const DataType &newDataType);
Tensor Floor(const Tensor &operand, const DataType &newDataType);
Tensor Round(const Tensor &operand, const DataType &newDataType);

Tensor Exp(const Tensor &operand);
Tensor Sqrt(const Tensor &operand);
Tensor Reciprocal(const Tensor &operand);

Tensor Reshape(const Tensor &input, const std::vector<int> &dstshape);
Tensor Sqrt_new(const Tensor &operand);
Tensor Reciprocal_new(const Tensor &operand);
Tensor Duplicate_new(const Tensor &operand);
Tensor Gather(const Tensor &params, const Tensor &indices, int axis);
Tensor GatherElement(const Tensor &params, const Tensor &indices, int axis);
Tensor ScatterElement(const Tensor &src, const Tensor &idx, const Element &scalar, int axis);
Tensor IndexPut(const Tensor &src, std::vector<Tensor> indices, const Tensor &values);

Tensor RowSumExpand(const Tensor &operand);
Tensor RowMaxExpand(const Tensor &operand);

Tensor RowSumSingle(const Tensor &operand);
Tensor RowMaxSingle(const Tensor &operand);

Tensor RowSumSingle_new(const Tensor &operand, int asix = -1);
Tensor RowMaxSingle_new(const Tensor &operand, int asix = -1);

Tensor Compact(const Tensor &operand);

Tensor Add(const Tensor &operand1, const Tensor &operand2);
Tensor Sub(const Tensor &operand1, const Tensor &operand2);
Tensor Div(const Tensor &operand1, const Tensor &operand2);
Tensor Mul(const Tensor &operand1, const Tensor &operand2);
Tensor AddS(const Tensor &operand1, const Element &operand2);
Tensor SubS(const Tensor &operand1, const Element &operand2);
Tensor DivS(const Tensor &operand1, const Element &operand2);
Tensor MulS(const Tensor &operand1, const Element &operand2);

Tensor Add_new(const Tensor &operand1, const Tensor &operand2);
Tensor Sub_new(const Tensor &operand1, const Tensor &operand2);
Tensor Div_new(const Tensor &operand1, const Tensor &operand2);
Tensor Mul_new(const Tensor &operand1, const Tensor &operand2);
Tensor Exp_new(const Tensor &operand);
Tensor AddS_new(const Tensor &operand1, const Element &operand2);
Tensor SubS_new(const Tensor &operand1, const Element &operand2);
Tensor DivS_new(const Tensor &operand1, const Element &operand2);
Tensor MulS_new(const Tensor &operand1, const Element &operand2);
Tensor Unsqueeze(const Tensor &old, int unsqueeze_dim = 1);

Tensor TensorIndex(const Tensor &params, const Tensor &indices);
Tensor ScatterUpdate(const Tensor &dst, const Tensor &index, const Tensor &src, int axis);

Tensor VectorMax(const Tensor &operand1, const Tensor &operand2);

Tensor Expand(const Tensor &operand, DataType dataType, const std::vector<int> &shape);

Tensor Assemble(const std::vector<std::pair<Tensor, std::vector<int>>> &tensors);

Tensor Sin(Tensor operand);
Tensor Cos(Tensor operand);
Tensor Softmax(const Tensor &operand);
Tensor RmsNorm(const Tensor &operand);
Tensor Concat(const std::vector<Tensor> &tensorList, int axis);
Tensor Concat_New(const std::vector<Tensor> &tensorList, int axis);
Tensor NewCompact(const Tensor &operand);
Tensor Pad(const Tensor &old, const std::vector<int> &shape);

Tensor Assign(const Tensor &operand);
Tensor Reshape(const Tensor &operand, const std::vector<int> &dstshape);

// Begin: add for TOPK and ArgSort
std::tuple<Tensor, Tensor> TopK(const Tensor &operand, const int& k, int axis);
Tensor ArgSort(const Tensor &operand, int axis);
// End  : add for TOPK and ArgSort

Tensor Softmax_new(const Tensor &operand);
Tensor RmsNorm_New(const Tensor &operand);

Tensor RotateHalf(const Tensor &input);

struct RoPETileShapeConfig {
    std::vector<int> TwoDimsTileShape;
    std::vector<int> ThreeDimsTileShape;
    std::vector<int> FourDimsTileShape;
    std::vector<int> FiveDimsTileShape;
};

void ApplyRotaryPosEmb(const Tensor &q, const Tensor &k, const Tensor &cos, const Tensor &sin,
    const Tensor &positionIds, Tensor &qEmbed, Tensor &kEmbed, const int unsqueezeDim = 1,
    const RoPETileShapeConfig &ropeTileShapeConfig = {});

namespace Matrix {
struct BMMTileShapeConfig {
    std::vector<int> MatATileShape {};
    std::vector<int> MatBTileShape {};
    std::vector<int> InnerTileShape {};
    std::vector<int> MatCTileShape {};
};

Tensor A_Batch_MUL_B_3D(DataType dataType, const Tensor &operand1, const Tensor &operand2, const BMMTileShapeConfig& bmmCfg);
Tensor A_Batch_MUL_B_4D(DataType dataType, const Tensor &operand1, const Tensor &operand2, const BMMTileShapeConfig& bmmCfg);
Tensor A_Batch_MUL_B_T_3D(DataType dataType, const Tensor &operand1, const Tensor &operand2, const BMMTileShapeConfig& bmmCfg);
Tensor A_Batch_MUL_B_T_4D(DataType dataType, const Tensor &operand1, const Tensor &operand2, const BMMTileShapeConfig& bmmCfg);

template <bool transpose = false>
Tensor A_Batch_MUL_B(DataType dataType, const Tensor &operand1, const Tensor &operand2, const BMMTileShapeConfig& bmmCfg) {
    assert(operand1.GetShape().size() == operand2.GetShape().size());
    Tensor res;
    if constexpr (transpose) {
        if (operand1.GetShape().size() == 4) {
            res = A_Batch_MUL_B_T_4D(dataType, operand1, operand2, bmmCfg);
        } else {
            res = A_Batch_MUL_B_T_3D(dataType, operand1, operand2, bmmCfg);
        }
    } else {
        if (operand1.GetShape().size() == 4) {
            res = A_Batch_MUL_B_4D(dataType, operand1, operand2, bmmCfg);
        } else {
            res = A_Batch_MUL_B_3D(dataType, operand1, operand2, bmmCfg);
        }
    }
    return res;
};

Tensor A_MUL_B(DataType dataType, const Tensor &operand1, const Tensor &operand2);

template <DataType T = DataType::AST2_FP32>
Tensor A_MUL_B(const Tensor &operand1, const Tensor &operand2) {
    return A_MUL_B(T, operand1, operand2);
}

Tensor A_MUL_Bt(DataType dataType, const Tensor &operand1, const Tensor &operand2);

template <DataType T = DataType::AST2_FP32>
Tensor A_MUL_Bt(const Tensor &operand1, const Tensor &operand2) {
    return A_MUL_Bt(T, operand1, operand2);
}

Tensor A_MUL_Bt_FA2(const Tensor &operand1, const Tensor &operand2);
} // namespace Matrix

namespace Comm {
struct CommOpAttr {
    int shapeR;
    int offsetR;
    int shapeM;
    int offsetM;
    int groupIndex;
};

enum HcclReduceType {
    HCCL_REDUCE_ADD,
    HCCL_REDUCE_MAX,
    HCCL_REDUCE_MIN,
};
std::vector<Tensor> AllGather(const Tensor &in, const char *group);
Tensor ReduceScatter(const std::vector<Tensor> &in, const char *group, HcclReduceType reduceType);
Tensor AllReduce(const Tensor &in, const char *group, HcclReduceType reduceType);
std::vector<Tensor> AllToAll(const std::vector<Tensor> &in, const char *group);
Tensor Send(const Tensor &in, const char *group);
Tensor Recv(const Tensor &in, const char *group);
} // namespace Comm


}

#endif