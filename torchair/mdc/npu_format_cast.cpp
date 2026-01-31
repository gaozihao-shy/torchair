#include "torch_npu/inc/core/NPUStream.h"
#include "torch_npu/inc/core/NPUFormat.h"
#include "torch_npu/inc/core/NPUBridge.h"

#include "acl/acl_rt.h"

#include "npu_format_cast.h" 

namespace tng {
namespace mdc {

template<typename T>
constexpr T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

void trans_nd_to_nz(std::vector<int32_t>& weight_array, uint64_t k, uint64_t n, uint64_t c0_size)
{
    uint64_t block_size = 16;
    uint64_t k1 = ceil_div(k, block_size);
    uint64_t n1 = ceil_div(n, c0_size);
    uint64_t batch = weight_array.size() / (k * n);
    uint64_t weight_nz_size = batch * n1 * k1 * block_size * c0_size;
    std::vector<int32_t> weight_nz_array(weight_nz_size, 0);

    // (k, n) -> (n1, k1, k0, n0)
    // (k, n) -> (ceil_div(n, c0), ceil_div(k, 16), 16, c0)
    for (size_t out_idx = 0; out_idx < weight_array.size(); ++out_idx) {
        size_t idx_b = out_idx / (k * n);
        size_t idx = out_idx % (k * n);
        size_t idx_k = idx / n;
        size_t idx_n = idx % n;
        size_t idx_k0 = idx_k % block_size;
        size_t idx_k1 = idx_k / block_size;
        size_t idx_n0 = idx_n % c0_size;
        size_t idx_n1 = idx_n / c0_size;
        size_t new_idx = idx_b * n1 * k1 * block_size * c0_size +
                         idx_n1 * k1 * block_size * c0_size +
                         idx_k1 * block_size * c0_size +
                         idx_k0 * c0_size +
                         idx_n0;
        weight_nz_array[new_idx] = weight_array[out_idx];
    }
    // Using std::swap to efficiently exchange contents
    weight_array.swap(weight_nz_array);
}

int32_t GetStreamTimeout() {
    // 直接实现简单逻辑
    char* env_val = std::getenv("ACL_STREAM_TIMEOUT");
    int64_t envFlag = (env_val != nullptr) ? strtol(env_val, nullptr, 10) : -1;
    return static_cast<int32_t>(envFlag);
}

at::Tensor npu_format_cast_mdc(const at::Tensor& self, int64_t acl_format, c10::optional<int64_t> customize_dtype)
{
    // 只支持int32输入， acl_format=29，输出int32 C0=64
    uint64_t c0_size = 64;
    at::Tensor self_cpu = self.to("cpu");
    auto self_dim_num = self.dim();
    auto self_first_dim = self.size(self_dim_num - 2);
    auto self_last_dim = self.size(self_dim_num -1);
    std::vector<int32_t> self_data(self_cpu.data_ptr<int32_t>(), self_cpu.data_ptr<int32_t>() + self_cpu.numel());
    trans_nd_to_nz(self_data, self_first_dim, self_last_dim, c0_size);

    c10::TensorOptions options = self.options().dtype(self.dtype());
    at::Tensor result = at_npu::native::empty_with_format(self.sizes(), options, ACL_FORMAT_FRACTAL_NZ_C0_64);

    int64_t nbytes = self_data.size() * sizeof(int32_t);
    c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
    int32_t timeout = GetStreamTimeout();
    // 待补充校验
    aclrtSynchronizeStreamWithTimeout(stream, timeout);
    // 待补充校验
    aclrtMemcpy(const_cast<void*>(result.storage().unsafeGetStorageImpl()->data()), nbytes,
        self_data.data(), nbytes, ACL_MEMCPY_HOST_TO_DEVICE);
    result.set_(result.storage(), 0, self.sizes(), self.strides());

    return result;
}
}
}