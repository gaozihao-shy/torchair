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

TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);

}  // namespace torchast
#endif //TORCH_AIR_TORCH_AST_OP_H
