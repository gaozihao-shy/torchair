#ifndef TORCH_AIR_TORCH_AST_AST_H
#define TORCH_AIR_TORCH_AST_AST_H

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "AST2/ast_api.h"
#include "AST2/ast_op.h"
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

namespace {
    std::shared_ptr<Context> Ctx(CtxHandle handle);
} // namespace

int64_t GetTensorDtype(CtxHandle ctx_handle, TensorHandle handle);

int64_t GetTensorDimNum(CtxHandle ctx_handle, TensorHandle handle);

int64_t GetTensorDims(CtxHandle ctx_handle, TensorHandle handle, int64_t dim_num, int64_t *dims);

CtxHandle CreateContext();

void DestroyContext(CtxHandle ctx_handle);

TensorHandle CreateTensor(CtxHandle ctx, int64_t dtype, int64_t dim_num, const int64_t *dims);

TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y);

void Init(CtxHandle ctx_handle);

void BeginFunction(CtxHandle ctx_handle);

void EndFunction(CtxHandle ctx_handle);

void AstSetCubeTileShapes(CtxHandle ctx_handle, int64_t* m, int64_t* k, int64_t* n);

void AstSetVecTileShapes(CtxHandle ctx_handle, int64_t* shape, int32_t shape_size);

//void SetOpArgs(CtxHandle ctx_handle);

void Compile(CtxHandle ctx_handle);

int64_t GetWorkspaceSize(CtxHandle ctx_handle);

void Run(CtxHandle ctx_handle, void* workspace, void* stream, vector<void*> vec);

void AstFinalize();
}  // namespace torchast
#endif //TORCH_AIR_TORCH_AST_AST_H
