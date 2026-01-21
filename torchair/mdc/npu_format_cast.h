#ifndef TORCHAIR_TORCHAIR_MDC_NPU_FORMAT_CAST_H_
#define TORCHAIR_TORCHAIR_MDC_NPU_FORMAT_CAST_H_


#include <ATen/core/TensorBody.h>
#include <c10/util/Optional.h>

namespace tng {
namespace mdc {
at::Tensor npu_format_cast_mdc(
    const at::Tensor& self,
    int64_t acl_format,
    c10::optional<int64_t> customize_dtype
);
}
}
#endif  // TORCHAIR_TORCHAIR_MDC_NPU_FORMAT_CAST_H_