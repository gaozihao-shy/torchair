#ifndef TORCH_AIR_TORCH_AST_OP_H
#define TORCH_AIR_TORCH_AST_OP_H

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "AST2/ast_op.h"
#include "AST2/tensor.h"

using TensorHandle = int64_t;
using CtxHandle = int64_t;

namespace torchast {

TensorHandle Transpose(CtxHandle ctx_handle, const TensorHandle &operand, std::vector<int> transposeShape);
TensorHandle Cast(CtxHandle ctx_handle, TensorHandle x, std::string dtype);
TensorHandle Floor(CtxHandle ctx_handle, const TensorHandle &operand, std::string dtype);
TensorHandle Round(CtxHandle ctx_handle, const TensorHandle &operand, std::string dtype);

TensorHandle Exp(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle Sqrt(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle Reciprocal(CtxHandle ctx_handle, TensorHandle x);

TensorHandle Reshape(CtxHandle ctx_handle, const TensorHandle &input, const std::vector<int> &dstshape);
TensorHandle LogicalNot(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle Duplicate(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle Gather(CtxHandle ctx_handle, const TensorHandle &params, const TensorHandle &indices, int axis);
TensorHandle GatherElement(CtxHandle ctx_handle, const TensorHandle &params, const TensorHandle &indices, int axis);
// TensorHandle ScatterElement(CtxHandle ctx_handle, const TensorHandle &src, const TensorHandle &idx, const Element
// &scalar, int axis);
TensorHandle IndexPut(CtxHandle ctx_handle, const TensorHandle &src, std::vector<TensorHandle> indices,
                      const TensorHandle &values);

TensorHandle RowSumExpand(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle RowMaxExpand(CtxHandle ctx_handle, const TensorHandle &operand);

TensorHandle RowSumSingle(CtxHandle ctx_handle, TensorHandle x, int asix = -1);
TensorHandle RowMaxSingle(CtxHandle ctx_handle, TensorHandle x, int asix = -1);

TensorHandle Compact(CtxHandle ctx_handle, const TensorHandle &operand);

TensorHandle Add(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle Div(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle Mul(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
// TensorHandle AddS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);
// TensorHandle SubS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);
// TensorHandle DivS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);
// TensorHandle MulS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);

TensorHandle Unsqueeze(CtxHandle ctx_handle, const TensorHandle &old, int unsqueeze_dim = 1);

TensorHandle TensorIndex(CtxHandle ctx_handle, const TensorHandle &params, const TensorHandle &indices);
TensorHandle ScatterUpdate(CtxHandle ctx_handle, const TensorHandle &dst, const TensorHandle &index,
                           const TensorHandle &src, int axis = -1);

TensorHandle VectorMax(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);

TensorHandle Expand(CtxHandle ctx_handle, const TensorHandle &operand, const std::vector<int> &dstShape);
TensorHandle Expand(CtxHandle ctx_handle, const TensorHandle &operand, std::string dataType,
                    const std::vector<int> &shape);

TensorHandle Assemble(CtxHandle ctx_handle, const std::vector<std::pair<TensorHandle, std::vector<int>>> &tensors);

TensorHandle Sin(CtxHandle ctx_handle, TensorHandle operand);
TensorHandle Cos(CtxHandle ctx_handle, TensorHandle operand);
TensorHandle Softmax(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle RmsNorm(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle Concat(CtxHandle ctx_handle, const std::vector<TensorHandle> &tensorList, int axis);
TensorHandle NewCompact(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle Pad(CtxHandle ctx_handle, const TensorHandle &old, const std::vector<int> &shape);

TensorHandle Assign(CtxHandle ctx_handle, const TensorHandle &operand);

// Begin: add for TOPK and ArgSort
// std::tuple<TensorHandle, TensorHandle> TopK(CtxHandle ctx_handle, const TensorHandle &operand, const int& k, int
// axis);
TensorHandle ArgSort(CtxHandle ctx_handle, const TensorHandle &operand, int axis);
// End  : add for TOPK and ArgSort

TensorHandle Softmax_new(CtxHandle ctx_handle, const TensorHandle &operand);
TensorHandle RmsNorm_New(CtxHandle ctx_handle, const TensorHandle &operand);

TensorHandle RotateHalf(CtxHandle ctx_handle, const TensorHandle &input);

// moe
TensorHandle Sigmoid(CtxHandle ctx_handle, const TensorHandle &input);
// TensorHandle MaskFill(CtxHandle ctx_handle, const TensorHandle &operand1, const TensorHandle &operand2, const Element
// &value);

void ApplyRotaryPosEmb(CtxHandle ctx_handle, const TensorHandle &q, const TensorHandle &k, const TensorHandle &cos,
                       const TensorHandle &sin, const TensorHandle &positionIds, TensorHandle &qEmbed,
                       TensorHandle &kEmbed, const int unsqueezeDim = 1,
                       const ascend::RoPETileShapeConfig &ropeTileShapeConfig = {});

namespace Matrix {

TensorHandle A_Batch_MUL_B_3D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                              const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg);
TensorHandle A_Batch_MUL_B_4D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                              const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg);
TensorHandle A_Batch_MUL_B_T_3D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                                const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg);
TensorHandle A_Batch_MUL_B_T_4D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                                const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg);

TensorHandle A_Batch_MUL_B(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                           const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg);

TensorHandle A_MUL_B(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                     const TensorHandle &operand2);

TensorHandle A_MUL_Bt(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                      const TensorHandle &operand2);

TensorHandle A_MUL_Bt_FA2(CtxHandle ctx_handle, const TensorHandle &operand1, const TensorHandle &operand2);
}  // namespace Matrix

namespace Comm {

std::vector<TensorHandle> AllGather(CtxHandle ctx_handle, TensorHandle in, const char *group);
//TensorHandle ReduceScatter(CtxHandle ctx_handle, const std::vector<TensorHandle> &in, const char *group,
//                           std::string reduceType);
//TensorHandle AllReduce(CtxHandle ctx_handle, const TensorHandle &in, const char *group, std::string reduceType);
//std::vector<TensorHandle> AllToAll(CtxHandle ctx_handle, const std::vector<TensorHandle> &in, const char *group);
//TensorHandle Send(CtxHandle ctx_handle, const TensorHandle &in, const char *group);
//TensorHandle Recv(CtxHandle ctx_handle, const TensorHandle &in, const char *group);
}  // namespace Comm

TensorHandle View(CtxHandle ctx_handle, TensorHandle x, const std::vector<int> &new_shape,
                  const std::vector<int> &new_offset);

std::vector<ascend::Tensor> HandlesToTensors(CtxHandle ctx_handle, std::vector<TensorHandle> handles);

ascend::Comm::HcclReduceType StringToHcclReduceType(std::string reduce_type);

}  // namespace torchast
#endif  // TORCH_AIR_TORCH_AST_OP_H
