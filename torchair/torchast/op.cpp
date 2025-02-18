#include "pybind11/chrono.h"
#include "pybind11/complex.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#include "ast.h"
#include "op.h"

namespace py = pybind11;

namespace torchast {

TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = torchast::Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Sub(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle View(CtxHandle ctx_handle, TensorHandle x, const std::vector<int> &new_shape,
                  const std::vector<int> &new_offset) {
  auto ctx = torchast::Ctx(ctx_handle);
  ascend::Tensor operand = *(ctx->Get(x));
  return ctx->Add(std::make_shared<ascend::Tensor>(operand.view(new_shape, new_offset)));
}

TensorHandle AMatmulBt(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Matrix::A_MUL_Bt_FA2(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle RowMaxSingle(CtxHandle ctx_handle, TensorHandle x) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowMaxSingle(*(ctx->Get(x)))));
}

TensorHandle Exp(CtxHandle ctx_handle, TensorHandle x) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Exp(*(ctx->Get(x)))));
}

TensorHandle Cast(CtxHandle ctx_handle, TensorHandle x, std::string dtype) {
  auto ctx = Ctx(ctx_handle);
  ascend::DataType astDtype = ascend::String2DataType(dtype);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Cast(*(ctx->Get(x)), astDtype)));
}

TensorHandle RowSumSingle(CtxHandle ctx_handle, TensorHandle x) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowSumSingle(*(ctx->Get(x)))));
}

TensorHandle AMatmulB(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Matrix::A_MUL_B(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Reciprocal(CtxHandle ctx_handle, TensorHandle x) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Reciprocal(*(ctx->Get(x)))));
}

TensorHandle Mul(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Mul(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle VectorMax(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::VectorMax(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Add(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = Ctx(ctx_handle);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Add(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Assemble(CtxHandle ctx_handle, const std::vector<std::pair<TensorHandle, std::vector<int>>> &tensors) {
  auto ctx = Ctx(ctx_handle);
  std::vector<std::pair<ascend::Tensor, std::vector<int>>> aggregation;
  for (auto &[tensor, offset] : tensors) {
    aggregation.emplace_back(*(ctx->Get(tensor)), offset);
  }
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Assemble(aggregation)));
}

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

}  // namespace torchast