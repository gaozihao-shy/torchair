#include "pybind11/chrono.h"
#include "pybind11/complex.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#include "api.h"
#include "ast.h"

namespace py = pybind11;

namespace torchast {
TensorHandle CreateTensor(CtxHandle ctx_handle, std::string name, std::string dtype, std::vector<int>& dims) {
  std::cout << "CreateTensor start: " << name << ", dtype: " << dtype << std::endl;
  auto ctx = torchast::Ctx(ctx_handle);
  if (dims.empty()) {
    return kInvalidTensorHandle;
  }
  for (auto dim : dims) {
    std::cout << "dim is: " << dim << std::endl;
  }
  ascend::DataType astDtype = ascend::String2DataType(dtype);
  return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Tensor(astDtype, dims, name)));
}

void Init(const std::string& SocVersion) {
    ascend::AstInit(SocVersion);
}

void BeginFunction(CtxHandle ctx_handle) {
  auto ctx = torchast::Ctx(ctx_handle);
  std::cout << "AstBeginFunction start: " << ctx_handle <<std::endl;
  std::string str = "AST_FUNC_" + std::to_string(ctx_handle);
  ascend::AstBeginFunction(str, ctx->GetTensors());
}

void EndFunction(CtxHandle ctx_handle) {
    std::cout << "AstEndFunction start: " << ctx_handle <<std::endl;
    ascend::AstEndFunction();
}

void AstSetCubeTileShapes(CtxHandle ctx_handle, int64_t* m, int64_t* k, int64_t* n) {
  std::cout << "AstSetCubeTileShapes start: " << ctx_handle <<std::endl;
  constexpr int32_t shape_size = 2;
  std::vector<int> m_vec;
  std::vector<int> k_vec;
  std::vector<int> n_vec;
  m_vec.reserve(shape_size);
  for (int64_t i = 0; i < shape_size; ++i) {
    m_vec.push_back(int(m[i]));
    k_vec.push_back(int(k[i]));
    n_vec.push_back(int(n[i]));
  }
  std::array<int, shape_size> matrix_m_shape_arr;
  std::array<int, shape_size> matrix_k_shape_arr;
  std::array<int, shape_size> matrix_n_shape_arr;
  std::copy(m_vec.begin(), m_vec.end(), matrix_m_shape_arr.begin());
  std::copy(k_vec.begin(), k_vec.end(), matrix_k_shape_arr.begin());
  std::copy(n_vec.begin(), n_vec.end(), matrix_n_shape_arr.begin());

  ascend::AstSetCubeTileShapes(matrix_m_shape_arr, matrix_k_shape_arr, matrix_n_shape_arr);
}

void AstSetVecTileShapes(CtxHandle ctx_handle, std::vector<int>& tileShape) {
    std::cout << "AstSetVecTileShapes start: " << ctx_handle <<std::endl;
    ascend::AstSetVecTileShapes(tileShape);
}

void Compile(CtxHandle ctx_handle) {
    auto ctx = torchast::Ctx(ctx_handle);
    std::cout << "Compile start: " << ctx_handle <<std::endl;
    auto handle = ascend::AstCompile();
    ctx->setAstHandle(handle);
}

int64_t GetWorkspaceSize(CtxHandle ctx_handle) {
    auto ctx = torchast::Ctx(ctx_handle);
    auto handle = ctx->getAstHandle();
    uint64_t workspaceSize = 0;
    std::cout << "[AST] GetWorkspaceSize handle: " << handle << std::endl;
    auto ret = ascend::AstGetWorkspaceSize(handle, &workspaceSize);
    if (ret != 0) {
        std::cout << "[AST] GetWorkspaceSize failed" << std::endl;
        return -1;
    }
    std::cout << "[AST] GetWorkspaceSize: " << workspaceSize << " return: "<<ret<<std::endl;
    return workspaceSize;
}

void Run(CtxHandle ctx_handle, uintptr_t workspace, uintptr_t stream, const std::vector<uintptr_t>& args) {
  auto ctx = torchast::Ctx(ctx_handle);
  auto handle = ctx->getAstHandle();
  void* workspace_ptr = reinterpret_cast<void*>(workspace);
  void* stream_ptr = reinterpret_cast<void*>(stream);
  std::vector<void*> vec;
  for (auto ptr : args) {
    vec.push_back(reinterpret_cast<void*>(ptr));
  }
  ascend::AstRunAsync(handle, workspace_ptr, stream_ptr, vec);
}

void Assign(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
  auto ctx = torchast::Ctx(ctx_handle);
  ascend::AstAssign(*(ctx->Get(x)), *(ctx->Get(y)));
}

void AstFinalize() {
    std::cout << "[AST] astFinalize start: " << std::endl;
    ascend::AstFinalize();
}
}  // namespace torchast