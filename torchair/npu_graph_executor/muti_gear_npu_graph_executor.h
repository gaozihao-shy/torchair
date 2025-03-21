#ifndef TORCH_AIR_TORCH_AIR_MUTI_GEAR_NPU_GRAPH_EXECUTOR_NPU_GRAPH_EXECUTOR_H_
#define TORCH_AIR_TORCH_AIR_MUTI_GEAR_NPU_GRAPH_EXECUTOR_NPU_GRAPH_EXECUTOR_H_

#include "executor.h"
#include "graph/tensor.h"
#include "graph_data.h"
#include "memory/Allocator.h"
#include "static_npu_graph_executor.h"

#include <utility>

namespace tng {
class MutiGearNpuGraphExecutor : public StaticNpuGraphExecutor {
 public:
  explicit MutiGearNpuGraphExecutor(std::shared_ptr<tng::GraphData> graph_data)
      : StaticNpuGraphExecutor(std::move(graph_data)){};

  Status Run(const std::vector<at::Tensor> &torch_inputs, const std::vector<c10::optional<at::Tensor>> &torch_outputs,
             std::vector<at::Tensor> &outputs, void *stream) override;

 private:
  template <typename T>
  Status AssembleHostInputs(const at::Tensor &inputs, T &input_holders,
                            std::pair<at::Tensor, std::pair<size_t, size_t>> &host_input_holder_,
                            void *stream, bool is_first_run);

  template <typename T>
  Status AssembleInputs(const std::vector<at::Tensor> &inputs, std::vector<T> &input_holders, void *stream);

  std::vector<std::vector<int64_t>> input_gears_;
  std::vector<std::pair<at::Tensor, std::pair<size_t, size_t>>> host_input_holders_;
};
}  // namespace tng

#endif  // TORCH_AIR_TORCH_AIR_MUTI_GEAR_NPU_GRAPH_EXECUTOR_NPU_GRAPH_EXECUTOR_H_
