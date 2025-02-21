#ifndef TORCH_AIR_TORCH_AST_API_H
#define TORCH_AIR_TORCH_AST_API_H

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "AST2/ast_api.h"
#include "AST2/tensor.h"

using TensorHandle = int64_t;
using CtxHandle = int64_t;

namespace torchast_api {

TensorHandle CreateTensor(CtxHandle ctx, std::string name, std::string dtype, std::vector<int>& dims);

void Init(const std::string& SocVersion = "");

void BeginFunction(CtxHandle ctx_handle);

void EndFunction(CtxHandle ctx_handle);

void AstSetCubeTileShapes(CtxHandle ctx_handle, std::vector<int>& m_vec, std::vector<int>& k_vec, std::vector<int>& n_vec);

void AstSetVecTileShapes(CtxHandle ctx_handle, std::vector<int>& tileShape);

void Compile(CtxHandle ctx_handle);

int64_t GetWorkspaceSize(CtxHandle ctx_handle);

void Run(CtxHandle ctx_handle, uintptr_t workspace, uintptr_t stream, const std::vector<uintptr_t>& args);

void Assign(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);

void AstFinalize();
}  // namespace torchast_api
#endif //TORCH_AIR_TORCH_AST_API_H
