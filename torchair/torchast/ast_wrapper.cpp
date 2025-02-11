#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>
#include "../third_party/ast/include/external/AST2/ast_api.h"
#include "../third_party/ast/include/external/AST2/ast_op.h"
#include "../third_party/ast/include/external/AST2/tensor.h"
#include "../third_party/ast/include/external/AST2/data_type.h"


using TensorHandle = int64_t;
using CtxHandle = int64_t;
constexpr TensorHandle kInvalidTensorHandle = -1;

class Context {
public:
    Context() = default;
    ~Context() {
        for (size_t i = 0; i < tensors.size(); ++i) {
            std::cout << "[AST] Destroy tensor id=" << i << " " << tensors[i].get() << std::endl;
        }
        std::cout << "[AST] Destroy handle:  " << astHandle << std::endl;
    };

    virtual TensorHandle Add(const std::shared_ptr<ascend::Tensor> &tensor) {
        if (tensor == nullptr) {
            return kInvalidTensorHandle;
        }
        auto handle = TensorHandle(tensors.size());
        tensors.emplace_back(tensor);
        std::cout << "[AST] Create tensor id=" << handle << " " << tensor.get() << std::endl;
        return handle;
    }

    virtual std::shared_ptr<ascend::Tensor> Get(TensorHandle handle) {
        std::cout << "Context Get: " << handle << std::endl;
        if (handle < 0 || handle >= tensors.size()) {
            return nullptr;
        }
        std::cout << "tensors["<< handle << "] = " << tensors[handle] << std::endl;
        return tensors[handle];
    }

    virtual std::vector<ascend::Tensor> GetTensors() {
        std::vector<ascend::Tensor> tensor_vector;
        std::cout << "[AST] SETASTOPARGS, GetTensors, size: " << tensors.size() << std::endl;
        for (size_t i = 0; i < tensors.size(); ++i) {
            tensor_vector.push_back(*(tensors[i])); // 解引用并添加到新向量
        }
        return tensor_vector;
    }

    virtual void* getAstHandle() {
        return astHandle;
    }

    virtual void setAstHandle(void* astHandle) {
        std::cout<<"setAstHandle: "<<astHandle<<std::endl;
        this->astHandle = astHandle;
    }

private:
    std::vector<std::shared_ptr<ascend::Tensor>> tensors;
    void* astHandle;
};

class NullContext : public Context {
public:
    TensorHandle Add(const std::shared_ptr<ascend::Tensor> &tensor) override {
        return kInvalidTensorHandle;
    }

    std::shared_ptr<ascend::Tensor> Get(TensorHandle handle) override {
        return nullptr;
    }
};

class ContextManager {
public:
    static ContextManager &GetInstance() {
        static ContextManager instance;
        return instance;
    }

    std::shared_ptr<Context> Get(CtxHandle handle) {
        std::cout << "ContextManager Get: " << handle << std::endl;
        auto it = contexts.find(handle);
        if (it == contexts.end()) {
            return nullptr;
        }
        std::cout << "ContextManager Get it->first: " << it->first << std::endl;
        return it->second;
    }

    ~ContextManager() {
        for (auto &pair : contexts) {
            std::cout << "[AST] Destroy context " << pair.first << std::endl;
        }
        contexts.clear();
    }

    CtxHandle CreateContext() {
        auto ctx = std::make_shared<Context>();
        auto handle = CtxHandle(ctx.get());
        contexts[handle] = ctx;
        std::cout << "[AST] Create context " << handle << std::endl;
        return handle;
    }

    void DestroyContext(CtxHandle handle) {
        std::cout << "[AST] Destroy context " << handle << std::endl;
        contexts.erase(handle);
    }

private:
    ContextManager() = default;
    std::map<CtxHandle, std::shared_ptr<Context>> contexts;
};

namespace {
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
} // namespace

extern "C" {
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

int64_t GetTensorDims(CtxHandle ctx_handle, TensorHandle handle, int64_t dim_num, int64_t *dims) {
    auto tensor = Ctx(ctx_handle)->Get(handle);
    if (tensor == nullptr) {
        return -1;
    }
    std::vector<int> shape = (*tensor).GetShape();
    if (dim_num < int64_t(shape.size()) || dims == nullptr) {
        return -1;
    }
    for (int64_t i = 0; i < dim_num; ++i) {
        dims[i] = shape[i];
    }
    return int64_t(shape.size());
}

CtxHandle CreateContext() { return ContextManager::GetInstance().CreateContext(); }

void DestroyContext(CtxHandle ctx_handle) { ContextManager::GetInstance().DestroyContext(ctx_handle); }

TensorHandle CreateTensor(CtxHandle ctx_handle, char* name, char* dtype, int64_t dim_num, const int64_t *dims) {
    auto ctx = Ctx(ctx_handle);
    if (dims == nullptr || dim_num < 0) {
        return kInvalidTensorHandle;
    }
    std::vector<int32_t> vec_dims;
    vec_dims.reserve(dim_num);
    for (int64_t i = 0; i < dim_num; ++i) {
        vec_dims.push_back(int32_t(dims[i]));
    }
    std::string data_type(dtype);
    std::string tensor_name(name);
    ascend::DataType astDtype = ascend::String2DataType(data_type);
    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Tensor(astDtype, vec_dims, tensor_name)));
}

TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
    auto ctx = Ctx(ctx_handle);
    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Sub(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Add(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
    auto ctx = Ctx(ctx_handle);
    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Add(*(ctx->Get(x)), *(ctx->Get(y)))));
}

TensorHandle Div(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
    auto ctx = Ctx(ctx_handle);
    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Div(*(ctx->Get(x)), *(ctx->Get(y)))));
}

void Assign(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
    auto ctx = Ctx(ctx_handle);
    ascend::AstAssign(*(ctx->Get(x)), *(ctx->Get(y)));
}

//TensorHandle Exp(CtxHandle ctx_handle, TensorHandle x) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Exp(*(ctx->Get(x)))));
//}
//
//TensorHandle RowMaxSingle(CtxHandle ctx_handle, TensorHandle x) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowMaxSingle(*(ctx->Get(x)))));
//}
//
//TensorHandle RowSumSingle(CtxHandle ctx_handle, TensorHandle x) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::RowSumSingle(*(ctx->Get(x)))));
//}
//
//TensorHandle AMatmulBt(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::A_MUL_Bt_FA2(*(ctx->Get(x)), *(ctx->Get(y)))));
//}
//
//TensorHandle AMatmulB(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::A_MUL_B(*(ctx->Get(x)), *(ctx->Get(y)))));
//}
//
//TensorHandle Cast(CtxHandle ctx_handle, TensorHandle x,  int64_t dType) {
//    auto ctx = Ctx(ctx_handle);
//    ascend::DataType astDtype = torchDtToAstDt.find(dType)->second;
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Cast(*(ctx->Get(x)), astDtype)));
//}
//
//TensorHandle Reciprocal(CtxHandle ctx_handle, TensorHandle x) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Reciprocal(*(ctx->Get(x)))));
//}
//
//TensorHandle VectorMax(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::VectorMax(*(ctx->Get(x)), *(ctx->Get(y)))));
//}
//
//TensorHandle Mul(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Mul(*(ctx->Get(x)), *(ctx->Get(y)))));
//}
//
//TensorHandle ReduceMax(CtxHandle ctx_handle, TensorHandle x, int64_t* axes, int32_t axes_size) {
//    std::vector<int> _axes;
//    _axes.reserve(axes_size);
//    for (int64_t i = 0; i < axes_size; ++i) {
//        _axes.push_back(int(axes[i]));
//    }
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::ReduceMax(*(ctx->Get(x)), _axes)));
//}
//
//TensorHandle ReduceSum(CtxHandle ctx_handle, TensorHandle x, int64_t* axes, int32_t axes_size) {
//    std::vector<int> _axes;
//    _axes.reserve(axes_size);
//    for (int64_t i = 0; i < axes_size; ++i) {
//        _axes.push_back(int(axes[i]));
//    }
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::ReduceSum(*(ctx->Get(x)), _axes)));
//}
//
//TensorHandle ReduceMaxExpand(CtxHandle ctx_handle, TensorHandle x, int64_t* axes, int32_t axes_size) {
//    std::vector<int> _axes;
//    _axes.reserve(axes_size);
//    for (int64_t i = 0; i < axes_size; ++i) {
//        _axes.push_back(int(axes[i]));
//    }
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::ascend::TensorReduceMaxExpand(*(ctx->Get(x)), _axes)));
//}
//
//TensorHandle ReduceSumExpand(CtxHandle ctx_handle, TensorHandle x, int64_t* axes, int32_t axes_size) {
//    std::vector<int> _axes;
//    _axes.reserve(axes_size);
//    for (int64_t i = 0; i < axes_size; ++i) {
//        _axes.push_back(int(axes[i]));
//    }
//
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::ReduceSumExpand(*(ctx->Get(x)), _axes)));
//}
//
//TensorHandle View(CtxHandle ctx_handle, TensorHandle x, int64_t* shape, int32_t shape_size, int64_t* offset, int32_t offset_size) {
//    std::vector<int> _shape;
//    _shape.reserve(shape_size);
//    for (int64_t i = 0; i < shape_size; ++i) {
//        _shape.push_back(int(shape[i]));
//    }
//    std::vector<int> _offset;
//    _offset.reserve(offset_size);
//    for (int64_t i = 0; i < offset_size; ++i) {
//        _offset.push_back(int(offset[i]));
//    }
//    auto ctx = Ctx(ctx_handle);
//    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::View(*(ctx->Get(x)), _shape, _offset)));
//}

void Init(CtxHandle ctx_handle) {
    std::cout << "Init start: " <<ctx_handle<<std::endl;
    ascend::AstInit();
}

void BeginFunction(CtxHandle ctx_handle) {
    auto ctx = Ctx(ctx_handle);
    std::cout << "AstBeginFunction start: " <<ctx_handle<<std::endl;
    std::string str = "AST_FUNC_" + std::to_string(ctx_handle);
    ascend::AstBeginFunction(str, ctx->GetTensors());
}

void EndFunction(CtxHandle ctx_handle) {
    std::cout << "AstEndFunction start: " <<ctx_handle<<std::endl;
    ascend::AstEndFunction();
}

void AstSetCubeTileShapes(CtxHandle ctx_handle, int64_t* m, int64_t* k, int64_t* n) {
    std::cout << "AstSetCubeTileShapes start: " <<ctx_handle<<std::endl;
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

void AstSetVecTileShapes(CtxHandle ctx_handle, int64_t* shape, int32_t shape_size) {
    std::cout << "AstSetVecTileShapes start: " <<ctx_handle<<std::endl;
    std::vector<int> _shape;
    _shape.reserve(shape_size);
    for (int64_t i = 0; i < shape_size; ++i) {
        _shape.push_back(int(shape[i]));
    }
    ascend::AstSetVecTileShapes(_shape);
}

void Compile(CtxHandle ctx_handle) {
    auto ctx = Ctx(ctx_handle);
    std::cout << "Compile start: " <<ctx_handle<<std::endl;
    auto handle = ascend::AstCompile();
    ctx->setAstHandle(handle);
}

int64_t GetWorkspaceSize(CtxHandle ctx_handle) {
    auto ctx = Ctx(ctx_handle);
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

void Run(CtxHandle ctx_handle, void* workspace, void* stream, void** args, int32_t args_size) {
    std::vector<void*> vec(args, args + args_size);
    std::cout << "[AST] stream: " << stream << std::endl;
    for (auto arg : vec) {
        std::cout << "[AST] arg: " << arg << std::endl;
    }

    auto ctx = Ctx(ctx_handle);
    auto handle = ctx->getAstHandle();
    std::cout << "[AST] run handle: " << handle << std::endl;
    std::cout << "[AST] workspace: " << workspace << std::endl;
    std::cout << "[AST] astRun start: " << std::endl;
    ascend::AstRunAsync(handle, workspace, stream, vec);
}

void AstFinalize() {
    std::cout << "[AST] astFinalize start: " << std::endl;
    ascend::AstFinalize();
}

};
