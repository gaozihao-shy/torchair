#include "pybind11/chrono.h"
#include "pybind11/complex.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#include "op.h"
#include "ast.h"

namespace py = pybind11;


namespace torchast {

TensorHandle Sub(CtxHandle ctx_handle, TensorHandle x, TensorHandle y) {
    auto ctx = torchast::Ctx(ctx_handle);
    return ctx->Add(std::make_shared<ascend::Tensor>(ascend::Sub(*(ctx->Get(x)), *(ctx->Get(y)))));
}

}  // namespace torchast