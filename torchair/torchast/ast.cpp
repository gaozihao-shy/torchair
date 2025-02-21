#include "pybind11/chrono.h"
#include "pybind11/complex.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#include "ast.h"

namespace py = pybind11;


namespace torchast {
Context::~Context() {
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::cout << "[AST] Destroy tensor id=" << i << " " << tensors[i].get() << std::endl;
    }
    std::cout << "[AST] Destroy handle:  " << astHandle << std::endl;
};

TensorHandle Context::Add(const std::shared_ptr<ascend::Tensor> &tensor) {
    if (tensor == nullptr) {
        return kInvalidTensorHandle;
    }
    auto handle = TensorHandle(tensors.size());
    tensors.emplace_back(tensor);
    std::cout << "[AST] Create tensor id=" << handle << " " << tensor.get() << std::endl;
    return handle;
}

std::shared_ptr<ascend::Tensor> Context::Get(TensorHandle handle) {
    std::cout << "Context Get: " << handle << std::endl;
    if (handle < 0 || handle >= tensors.size()) {
        return nullptr;
    }
    std::cout << "tensors["<< handle << "] = " << tensors[handle] << std::endl;
    return tensors[handle];
}

std::vector<ascend::Tensor> Context::GetAstOpArgsTensors() {
    std::vector<ascend::Tensor> tensor_vector;
    std::cout << "[AST] SETASTOPARGS, GetTensors, size: " << tensors.size() << std::endl;
    for (size_t i = 0; i < tensors.size(); ++i) {
        tensor_vector.push_back(*(tensors[i])); // 解引用并添加到新向量
    }
    return tensor_vector;
}

void* Context::getAstHandle() {
    return astHandle;
}

void Context::setAstHandle(void* astHandle) {
    std::cout<<"setAstHandle: "<< astHandle <<std::endl;
    this->astHandle = astHandle;
}

TensorHandle NullContext::Add(const std::shared_ptr<ascend::Tensor> &tensor) {
    return kInvalidTensorHandle;
}

std::shared_ptr<ascend::Tensor> NullContext::Get(TensorHandle handle) {
    return nullptr;
}


ContextManager &ContextManager::GetInstance() {
    static ContextManager instance;
    return instance;
}

std::shared_ptr<Context> ContextManager::Get(CtxHandle handle) {
    std::cout << "ContextManager Get: " << handle << std::endl;
    auto it = contexts.find(handle);
    if (it == contexts.end()) {
        return nullptr;
    }
    std::cout << "ContextManager Get it->first: " << it->first << std::endl;
    return it->second;
}

ContextManager::~ContextManager() {
    for (auto &pair : contexts) {
        std::cout << "[AST] Destroy context " << pair.first << std::endl;
    }
    contexts.clear();
}

CtxHandle ContextManager::CreateContext() {
    auto ctx = std::make_shared<Context>();
    auto handle = CtxHandle(ctx.get());
    contexts[handle] = ctx;
    std::cout << "[AST] Create context " << handle << std::endl;
    return handle;
}

void ContextManager::DestroyContext(CtxHandle handle) {
    std::cout << "[AST] Destroy context " << handle << std::endl;
    contexts.erase(handle);
}

std::shared_ptr<Context> Ctx(CtxHandle handle) {
  static auto null_context = std::make_shared<NullContext>();
  std::cout << "Ctx(CtxHandle handle): " << handle << std::endl;
  auto ctx = ContextManager::GetInstance().Get(handle);
  if (ctx == nullptr) {
    std::cout << "Context not found:" << handle << std::endl;
    return null_context;
  }
  return ctx;
}

std::string GetTensorDtype(CtxHandle ctx_handle, TensorHandle handle) {
  auto tensor = Ctx(ctx_handle)->Get(handle);
  if (tensor == nullptr) {
    return "";
  }
  ascend::DataType data_type = (*tensor).GetDataType();
  return ascend::DataType2String(data_type);
}

int64_t GetTensorDimNum(CtxHandle ctx_handle, TensorHandle handle) {
  auto tensor = Ctx(ctx_handle)->Get(handle);
  if (tensor == nullptr) {
    std::cout << "GetTensorDimNum failed" << std::endl;
    return -1;
  }
  std::vector<int> shape = (*tensor).GetShape();
  return int64_t(shape.size());
}

std::vector<int> GetTensorDims(CtxHandle ctx_handle, TensorHandle handle) {
  auto tensor = Ctx(ctx_handle)->Get(handle);
  if (tensor == nullptr) {
    return {};
  }
  return (*tensor).GetShape();
}

CtxHandle CreateContext() { return ContextManager::GetInstance().CreateContext(); }

void DestroyContext(CtxHandle ctx_handle) { ContextManager::GetInstance().DestroyContext(ctx_handle); }

}  // namespace torchast