#ifndef TORCH_AIR_TORCH_AST_AST_H
#define TORCH_AIR_TORCH_AST_AST_H

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>


#include "AST2/tensor.h"

namespace torchast {
using TensorHandle = int64_t;
using CtxHandle = int64_t;
constexpr TensorHandle kInvalidTensorHandle = -1;


class Context {
public:
    Context() = default;
    ~Context();

    virtual TensorHandle Add(const std::shared_ptr<ascend::Tensor> &tensor);

    virtual std::shared_ptr<ascend::Tensor> Get(TensorHandle handle);

    virtual std::vector<ascend::Tensor> GetTensors();

    virtual void* getAstHandle();

    virtual void setAstHandle(void* astHandle);


private:
    std::vector<std::shared_ptr<ascend::Tensor>> tensors;
    void* astHandle;
};

class NullContext : public Context {
public:
    TensorHandle Add(const std::shared_ptr<ascend::Tensor> &tensor) override;

    std::shared_ptr<ascend::Tensor> Get(TensorHandle handle) override;
};

class ContextManager {
public:
    static ContextManager &GetInstance();

    std::shared_ptr<Context> Get(CtxHandle handle);

    ~ContextManager();

    CtxHandle CreateContext();

    void DestroyContext(CtxHandle handle);

private:
    ContextManager() = default;
    std::map<CtxHandle, std::shared_ptr<Context>> contexts;
};

std::shared_ptr<Context> Ctx(CtxHandle handle);

std::string GetTensorDtype(CtxHandle ctx_handle, TensorHandle handle);

int64_t GetTensorDimNum(CtxHandle ctx_handle, TensorHandle handle);

std::vector<int> GetTensorDims(CtxHandle ctx_handle, TensorHandle handle);

CtxHandle CreateContext();

void DestroyContext(CtxHandle ctx_handle);

}  // namespace torchast
#endif //TORCH_AIR_TORCH_AST_AST_H
