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
struct RoPETileShapeConfig {
  std::vector<int> TwoDimsTileShape;
  std::vector<int> ThreeDimsTileShape;
  std::vector<int> FourDimsTileShape;
  std::vector<int> FiveDimsTileShape;
};

TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle Exp(CtxHandle ctx_handle, TensorHandle x);
TensorHandle View(CtxHandle ctx_handle, TensorHandle x, const std::vector<int> &new_shape,
                  const std::vector<int> &new_offset);
TensorHandle AMatmulBt(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle RowMaxSingle(CtxHandle ctx_handle, TensorHandle x);
TensorHandle Cast(CtxHandle ctx_handle, TensorHandle x, std::string dtype);
TensorHandle RowSumSingle(CtxHandle ctx_handle, TensorHandle x);
TensorHandle AMatmulB(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle Reciprocal(CtxHandle ctx_handle, TensorHandle x);
TensorHandle Mul(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle VectorMax(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle Add(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);
TensorHandle Assemble(CtxHandle ctx_handle, const std::vector<std::pair<TensorHandle, std::vector<int>>> &tensors);
std::vector<TensorHandle> AllGather(CtxHandle ctx_handle, TensorHandle in, const char *group);

}  // namespace torchast
#endif  // TORCH_AIR_TORCH_AST_OP_H
