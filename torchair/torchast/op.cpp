#include "pybind11/chrono.h"
#include "pybind11/complex.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#include "ast.h"
#include "op.h"

namespace py = pybind11;

namespace torchast {

TensorHandle Transpose(CtxHandle ctx_handle, const TensorHandle &operand, std::vector<int> transposeShape) {
  auto ctx = torchast::Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Transpose(*(ctx->Get(operand)), transposeShape)));
}

TensorHandle Cast(CtxHandle ctx_handle, TensorHandle x, std::string dtype) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astDtype = ascend::String2DataType(dtype);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Cast(*(ctx->Get(x)), astDtype)));
}

TensorHandle Floor(CtxHandle ctx_handle, const TensorHandle &operand, std::string dtype) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astDtype = ascend::String2DataType(dtype);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Floor(*(ctx->Get(operand)), astDtype)));
}

TensorHandle Round(CtxHandle ctx_handle, const TensorHandle &operand, std::string dtype) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astDtype = ascend::String2DataType(dtype);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Round(*(ctx->Get(operand)), astDtype)));
}

TensorHandle Exp(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Exp(*(ctx->Get(operand)))));
}

TensorHandle Sqrt(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Sqrt(*(ctx->Get(operand)))));
}

TensorHandle Reciprocal(CtxHandle ctx_handle, TensorHandle x) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Reciprocal(*(ctx->Get(x)))));
}

TensorHandle Reshape(CtxHandle ctx_handle, const TensorHandle &input, const std::vector<int> &dstshape) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Reshape(*(ctx->Get(input)), dstshape)));
}

TensorHandle LogicalNot(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::LogicalNot(*(ctx->Get(operand)))));
}

TensorHandle Duplicate(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Duplicate(*(ctx->Get(operand)))));
}

TensorHandle Gather(CtxHandle ctx_handle, const TensorHandle &params, const TensorHandle &indices, int axis) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Gather(*(ctx->Get(params)), *(ctx->Get(indices)), axis)));
}

TensorHandle GatherElement(CtxHandle ctx_handle, const TensorHandle &params, const TensorHandle &indices, int axis) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Gather(*(ctx->Get(params)), *(ctx->Get(indices)), axis)));
}

// TensorHandle ScatterElement(CtxHandle ctx_handle, const TensorHandle &src, const TensorHandle &idx, const Element
// &scalar, int axis);

TensorHandle IndexPut(CtxHandle ctx_handle, const TensorHandle &src, std::vector<TensorHandle> indices,
                      const TensorHandle &values) {
  auto ctx = Ctx(ctx_handle);
  std::vector<ascend::Tensor> indices_list = torchast::HandlesToTensors(ctx_handle, indices);
  return ctx->Add(
      std::make_shared<ascend::Tensor>(ascend::IndexPut(*(ctx->Get(src)), indices_list, *(ctx->Get(values)))));
}

TensorHandle RowSumExpand(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowSumExpand(*(ctx->Get(operand)))));
}

TensorHandle RowMaxExpand(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowMaxExpand(*(ctx->Get(operand)))));
}

TensorHandle RowSumSingle(CtxHandle ctx_handle, TensorHandle x, int asix) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowSumSingle(*(ctx->Get(x)), asix)));
}

TensorHandle RowMaxSingle(CtxHandle ctx_handle, TensorHandle x, int asix) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowMaxSingle(*(ctx->Get(x)), asix)));
}

TensorHandle Compact(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Compact(*(ctx->Get(operand)))));
}

TensorHandle Add(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Add(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = torchast::Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Sub(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Div(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Div(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Mul(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Mul(*(ctx->Get(x)), *(ctx->Get(y)))));
}

// TensorHandle AddS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);
// TensorHandle SubS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);
// TensorHandle DivS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);
// TensorHandle MulS(CtxHandle ctx_handle, const TensorHandle &operand1, const Element &operand2);

TensorHandle Unsqueeze(CtxHandle ctx_handle, const TensorHandle &old, int unsqueeze_dim) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Unsqueeze(*(ctx->Get(old)), unsqueeze_dim)));
}

TensorHandle TensorIndex(CtxHandle ctx_handle, const TensorHandle &params, const TensorHandle &indices) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::TensorIndex(*(ctx->Get(params)), *(ctx->Get(indices)))));
}

TensorHandle ScatterUpdate(CtxHandle ctx_handle, const TensorHandle &dst, const TensorHandle &index,
                           const TensorHandle &src, int axis) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(
      ascend::ScatterUpdate(*(ctx->Get(dst)), *(ctx->Get(index)), *(ctx->Get(src)), axis)));
}

TensorHandle VectorMax(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::VectorMax(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Expand(CtxHandle ctx_handle, const TensorHandle &operand, const std::vector<int> &dstShape) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Expand(*(ctx->Get(operand)), dstShape)));
}

TensorHandle Expand(CtxHandle ctx_handle, const TensorHandle &operand, std::string dataType,
                    const std::vector<int> &shape) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astDtype = ascend::String2DataType(dataType);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Expand(*(ctx->Get(operand)), astDtype, shape)));
}

TensorHandle Assemble(CtxHandle ctx_handle, const std::vector<std::pair<TensorHandle, std::vector<int>>> &tensors) {
  auto ctx = Ctx(ctx_handle);
  std::vector<std::pair<ascend::Tensor, std::vector<int>>> aggregation;
  for (auto &[tensor, offset] : tensors) {
    aggregation.emplace_back(*(ctx->Get(tensor)), offset);
  }
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Assemble(aggregation)));
}

TensorHandle Sin(CtxHandle ctx_handle, TensorHandle x) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Sin(*(ctx->Get(x)))));
}

TensorHandle Cos(CtxHandle ctx_handle, TensorHandle x) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Cos(*(ctx->Get(x)))));
}

TensorHandle Softmax(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Softmax(*(ctx->Get(operand)))));
}

TensorHandle RmsNorm(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RmsNorm(*(ctx->Get(operand)))));
}

TensorHandle Concat(CtxHandle ctx_handle, const std::vector<TensorHandle> &tensorList, int axis) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Concat(torchast::HandlesToTensors(ctx_handle, tensorList), axis)));
}

TensorHandle NewCompact(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::NewCompact(*(ctx->Get(operand)))));
}

TensorHandle Pad(CtxHandle ctx_handle, const TensorHandle &old, const std::vector<int> &shape) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Pad(*(ctx->Get(old)), shape)));
}

TensorHandle Assign(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Assign(*(ctx->Get(operand)))));
}


// std::tuple<TensorHandle, TensorHandle> TopK(CtxHandle ctx_handle, const TensorHandle &operand, const int& k, int
// axis);
TensorHandle ArgSort(CtxHandle ctx_handle, const TensorHandle &operand, int axis) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::ArgSort(*(ctx->Get(operand)), axis)));
}

TensorHandle Softmax_new(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Softmax_new(*(ctx->Get(operand)))));
}

TensorHandle RmsNorm_New(CtxHandle ctx_handle, const TensorHandle &operand) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RmsNorm_New(*(ctx->Get(operand)))));
}

TensorHandle RotateHalf(CtxHandle ctx_handle, const TensorHandle &input) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RotateHalf(*(ctx->Get(input)))));
}

TensorHandle Sigmoid(CtxHandle ctx_handle, const TensorHandle &input) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Sigmoid(*(ctx->Get(input)))));
}

// TensorHandle MaskFill(CtxHandle ctx_handle, const TensorHandle &operand1, const TensorHandle &operand2, const Element
// &value);

void ApplyRotaryPosEmb(CtxHandle ctx_handle, const TensorHandle &q, const TensorHandle &k, const TensorHandle &cos,
                       const TensorHandle &sin, const TensorHandle &positionIds, TensorHandle &qEmbed,
                       TensorHandle &kEmbed, const int unsqueezeDim,
                       const ascend::RoPETileShapeConfig &ropeTileShapeConfig) {
  auto ctx = Ctx(ctx_handle);
  return ascend::ApplyRotaryPosEmb(*(ctx->Get(q)), *(ctx->Get(k)), *(ctx->Get(cos)), *(ctx->Get(sin)),
                                   *(ctx->Get(positionIds)), *(ctx->Get(qEmbed)), *(ctx->Get(kEmbed)), unsqueezeDim,
                                   ropeTileShapeConfig);
}
namespace Matrix {

TensorHandle A_Batch_MUL_B_3D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                              const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astType = ascend::String2DataType(dataType);
  return ctx->Add(std::make_shared<ascend::Tensor>(
      ascend::Matrix::A_Batch_MUL_B_3D(astType, *(ctx->Get(operand1)), *(ctx->Get(operand2)), bmmCfg)));
}

TensorHandle A_Batch_MUL_B_4D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                              const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astType = ascend::String2DataType(dataType);
  return ctx->Add(std::make_shared<ascend::Tensor>(
      ascend::Matrix::A_Batch_MUL_B_4D(astType, *(ctx->Get(operand1)), *(ctx->Get(operand2)), bmmCfg)));
}
TensorHandle A_Batch_MUL_B_T_3D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                                const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astType = ascend::String2DataType(dataType);
  return ctx->Add(std::make_shared<ascend::Tensor>(
      ascend::Matrix::A_Batch_MUL_B_T_3D(astType, *(ctx->Get(operand1)), *(ctx->Get(operand2)), bmmCfg)));
}
TensorHandle A_Batch_MUL_B_T_4D(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                                const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astType = ascend::String2DataType(dataType);
  return ctx->Add(std::make_shared<ascend::Tensor>(
      ascend::Matrix::A_Batch_MUL_B_T_3D(astType, *(ctx->Get(operand1)), *(ctx->Get(operand2)), bmmCfg)));
}

TensorHandle A_Batch_MUL_B(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                           const TensorHandle &operand2, const ascend::Matrix::BMMTileShapeConfig &bmmCfg) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astType = ascend::String2DataType(dataType);
  return ctx->Add(std::make_shared<ascend::Tensor>(
      ascend::Matrix::A_Batch_MUL_B(astType, *(ctx->Get(operand1)), *(ctx->Get(operand2)), bmmCfg)));

}

TensorHandle A_MUL_B(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                     const TensorHandle &operand2) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astType = ascend::String2DataType(dataType);
  return ctx->Add(
      std::make_shared<ascend::Tensor>(ascend::Matrix::A_MUL_B(astType, *(ctx->Get(operand1)), *(ctx->Get(operand2)))));
}

TensorHandle A_MUL_Bt(CtxHandle ctx_handle, std::string dataType, const TensorHandle &operand1,
                      const TensorHandle &operand2) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astType = ascend::String2DataType(dataType);
  return ctx->Add(std::make_shared<ascend::Tensor>(
      ascend::Matrix::A_MUL_Bt(astType, *(ctx->Get(operand1)), *(ctx->Get(operand2)))));
}

TensorHandle A_MUL_Bt_FA2(CtxHandle ctx_handle, const TensorHandle &operand1, const TensorHandle &operand2) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(
      std::make_shared<ascend::Tensor>(ascend::Matrix::A_MUL_Bt(*(ctx->Get(operand1)), *(ctx->Get(operand2)))));
}
}  // namespace Matrix

namespace Comm {

std::vector<TensorHandle> AllGather(CtxHandle ctx_handle, TensorHandle in, const char *group) {
  auto ctx = Ctx(ctx_handle);
  std::vector<ascend::Tensor> out = ascend::Comm::AllGather(*(ctx->Get(in)), group);
  std::vector<TensorHandle> handle_list;
  for (ascend::Tensor &tensor : out) {
    TensorHandle current = ctx->Add(std::make_shared<ascend::Tensor>(tensor));
    handle_list.emplace_back(current);
  }
  return handle_list;
}

//TensorHandle ReduceScatter(CtxHandle ctx_handle, const std::vector<TensorHandle> &in, const char *group,
//                           std::string reduceType) {
//  auto ctx = Ctx(ctx_handle);
//  ascend::Comm::HcclReduceType op = torchast::StringToHcclReduceType(reduceType);
//  return ctx->Add(
//      std::make_shared<ascend::Tensor>(ascend::Comm::ReduceScatter(torchast::HandlesToTensors(ctx_handle, in), group, op)));
//}
//
//TensorHandle AllReduce(CtxHandle ctx_handle, const TensorHandle &in, const char *group, std::string reduceType) {
//  auto ctx = Ctx(ctx_handle);
//  ascend::Comm::HcclReduceType op = torchast::StringToHcclReduceType(reduceType);
//  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Comm::AllReduce(*(ctx->Get(in)), group, op)));
//}
//
//std::vector<TensorHandle> AllToAll(CtxHandle ctx_handle, const std::vector<TensorHandle> &in, const char *group) {
//  auto ctx = Ctx(ctx_handle);
//  std::vector<ascend::Tensor> tensors = ascend::Comm::AllToAll(torchast::HandlesToTensors(ctx_handle, in), group);
//  std::vector<TensorHandle> handle_list;
//  for (auto &tensor : tensors) {
//    TensorHandle current = ctx->Add(std::make_shared<ascend::Tensor>(tensor));
//    handle_list.emplace_back(current);
//  }
//  return handle_list;
//}

//TensorHandle Send(CtxHandle ctx_handle, const TensorHandle &in, const char *group) {
//  auto ctx = Ctx(ctx_handle);
//  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Comm::Send(*(ctx->Get(in)), group)));
//}
//
//TensorHandle Recv(CtxHandle ctx_handle, const TensorHandle &in, const char *group) {
//  auto ctx = Ctx(ctx_handle);
//  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Comm::Recv(*(ctx->Get(in)), group)));
//}
}  // namespace Comm

TensorHandle View(CtxHandle ctx_handle, TensorHandle x, const std::vector<int> &new_shape,
                  const std::vector<int> &new_offset) {
  auto ctx = torchast::Ctx(ctx_handle);
  ascend::Tensor operand = *(ctx->Get(x));
  return ctx->Add(std::make_shared<ascend::Tensor>(operand.view(new_shape, new_offset)));
}

std::vector<ascend::Tensor> HandlesToTensors(CtxHandle ctx_handle, std::vector<TensorHandle> handles) {
  auto ctx = Ctx(ctx_handle);
  std::vector<ascend::Tensor> tensor_list;
  for (TensorHandle handle : handles) {
    ascend::Tensor tensor = *(ctx->Get(handle));
    tensor_list.emplace_back(tensor);
  }
  return tensor_list;
}

ascend::Comm::HcclReduceType StringToHcclReduceType(std::string reduce_type) {
  if (reduce_type == "add") {
    return ascend::Comm::HcclReduceType::HCCL_REDUCE_ADD;
  }
  if (reduce_type == "max") {
    return ascend::Comm::HcclReduceType::HCCL_REDUCE_MAX;
  }
  if (reduce_type == "min") {
    return ascend::Comm::HcclReduceType::HCCL_REDUCE_MIN;
  }
  throw std::invalid_argument("Unknown HcclReduceType string");
}

};  // namespace torchast