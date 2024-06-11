#include "external/graph/types.h"
#include "muti_gear_npu_graph_executor.h"

#include <ATen/record_function.h>

#include <utility>
#include "checker.h"
#include "logger.h"
#include "session.h"
#include "torch/torch.h"
#include "utils.h"
#include "npu_utils.h"
#include "AllocatorManager.h"
#include "acl/acl_rt.h"

namespace tng {
namespace {
void FreeMemBlock(void *data) {
  if (data != nullptr) {
    static_cast<ge::MemBlock *>(data)->Free();
    data = nullptr;
  }
}

Status MakeAtTensor(ge::Tensor &ge_tensor, at::Tensor &tensor, at::TensorOptions &option, ge::MemBlock *block) {
  tensor = at::empty({0}, option);
  static torch::DeleterFnPtr kFreeMemBlock = &FreeMemBlock;
  at::DataPtr c10_data_ptr(block->GetAddr(), block, kFreeMemBlock, tensor.device());
  const std::vector<int64_t> &dims = GetGeTensorShape(ge_tensor);
  size_t tensor_nbytes = at::detail::computeStorageNbytesContiguous(dims, tensor.dtype().itemsize());

  at::Storage storage;
  // get npu storage constructor from register and construct storage
  auto fptr = c10::GetStorageImplCreate(c10::DeviceType::PrivateUse1);
  auto allocator = c10::GetAllocator(c10::DeviceType::PrivateUse1);
#if defined(TNG_TORCH_VERSION) && (TNG_TORCH_VERSION < 20300)  // v2.3.0
  storage = fptr(c10::StorageImpl::use_byte_size_t(), 0, allocator, true);
#else
  storage = fptr(c10::StorageImpl::use_byte_size_t(), 0, allocator->allocate(0), allocator, true);
#endif
  storage.unsafeGetStorageImpl()->set_nbytes(tensor_nbytes);
  storage.set_data_ptr(std::move(c10_data_ptr));

  tensor.set_(storage, 0, dims);
  return Status::Success();
}
}  // namespace

Status MutiGearNpuGraphExecutor::AssembleInputs(const std::vector<at::Tensor> &inputs, void *stream) {
  TNG_ASSERT(graph_data_->input_placements.size() == inputs.size());
  bool is_first_run = inputs_holder_.empty();
  if (is_first_run) {
    inputs_holder_.resize(inputs.size());
    host_input_holders_.resize(inputs.size());
    TNG_ASSERT(!graph_data_->inputs_shape.empty(), "Muti gear executor need set inputs_shape, but no set it.");
    for (size_t i = 0U; i < graph_data_->inputs_shape.size(); ++i) {
      std::vector<int64_t> gear_dims;
      for (size_t dim_index = 0U; dim_index < graph_data_->inputs_shape[i].size(); ++dim_index) {
        if (graph_data_->inputs_shape[i][dim_index] == -1) {
          gear_dims.push_back(dim_index);
        }
      }
      input_gears_.emplace_back(gear_dims);
    }
    TNG_LOG(DEBUG) << "Parse input_gears " << DebugString(input_gears_) << " from input shape "
                   <<  DebugString(graph_data_->inputs_shape);
  }
  for (size_t i = 0U; i < inputs.size(); ++i) {
    if (graph_data_->input_placements[i] == Placement::DEVICE) {
      if (!inputs[i].device().is_privateuseone()) {
        return Status::Error("Input %zu placement %s is incompatible with expected PrivateUse1.", i,
                             DebugString(inputs[i].device()).c_str());
      }
      if (is_first_run) {
        TNG_RETURN_IF_ERROR(AtNpuTensorToGeTensor(inputs[i], inputs_holder_[i]));
        if (!input_gears_[i].empty()) {
          TNG_ASSERT(inputs_holder_[i].GetFormat() == ge::FORMAT_ND, "Gear input must ND");
        }
      } else {
        if (!input_gears_[i].empty()) {
          // 只刷新特定维度的shape to ge tensor
          auto torch_size = inputs[i].sizes();
          TNG_RETURN_IF_ERROR(AssembleDataToGe(inputs[i], inputs_holder_[i]));
          for (auto dim : input_gears_[i]) {
            auto real_dim_shape = torch_size[dim];
            TNG_RETURN_IF_ERROR(AssembleOneDimToGe(inputs_holder_[i], dim, real_dim_shape));
          }
        } else {
          TNG_RETURN_IF_ERROR(AssembleDataToGe(inputs[i], inputs_holder_[i]));
        }
      }
      TNG_LOG(DEBUG) << "Assemble aten device input " << i << " " << DebugString(inputs[i]) << " to "
                     << DebugString(inputs_holder_[i]);
    } else if (graph_data_->input_placements[i] == Placement::HOST) {
      if (!inputs[i].device().is_cpu()) {
        return Status::Error("Input %zu placement %s is incompatible with expected CPU.", i,
                             DebugString(inputs[i].device()).c_str());
      }
      TNG_ASSERT(input_gears_[i].empty(), "CPU tensor unsupport set gears");
      TNG_LOG(DEBUG) << "Host input " << i << " " << DebugString(inputs[i]) << " need copy to device";

      if (is_first_run) {
        auto host_input_holder = at::empty(inputs[i].sizes(), inputs[i].options().device(at::kPrivateUse1));
        size_t copy_size = static_cast<size_t>(inputs[i].numel() * inputs[i].element_size());
        host_input_holders_[i] = std::make_pair(host_input_holder, copy_size);
        TNG_RETURN_IF_ERROR(AtTensorToGeTensor(host_input_holders_[i].first, inputs_holder_[i]));
      } else {
        auto ret = aclrtMemcpyAsync(host_input_holders_[i].first.data_ptr(), host_input_holders_[i].second,
                                    inputs[i].data_ptr(), host_input_holders_[i].second, ACL_MEMCPY_HOST_TO_DEVICE,
                                    stream);
        TNG_ASSERT(ret == ACL_ERROR_NONE, "ACL memory copy failed, return %d", ret);
      }
      TNG_LOG(DEBUG) << "Assemble aten host input " << i << " " << DebugString(inputs[i]) << " to "
                     << DebugString(inputs_holder_[i]);
    } else {
      TNG_ASSERT(false, "Invalid Placement::UNKNOWN of input %zu.", i);
    }
  }

  return Status::Success();
}

Status MutiGearNpuGraphExecutor::AssembleOutputs(const std::vector<c10::optional<at::Tensor>> &assigned_outputs,
                                                 std::vector<at::Tensor> &outputs, void *stream) {
  bool is_first_run = outputs_holder_.empty();
  if (is_first_run) {
    auto output_ge_dtypes = graph_data_->output_dtypes;
    TNG_ASSERT_GE_OK(graph_data_->summary->GetOutputShapes(output_shapes_));
    TNG_ASSERT_EQ(output_shapes_.size(), output_ge_dtypes.size());
    TNG_ASSERT_EQ(output_shapes_.size(), graph_data_->outputs_shape.size());
    outputs_holder_.resize(output_shapes_.size());
    output_options_.resize(output_shapes_.size());
    output_size_.resize(output_shapes_.size());
    output_gear_memblock_.resize(output_shapes_.size());

    TNG_ASSERT(assigned_outputs.empty() || assigned_outputs.size() == output_shapes_.size());
    for (size_t i = 0U; i < output_ge_dtypes.size(); ++i) {
      if (assigned_outputs.empty() || !assigned_outputs[i].has_value()) {
        c10::ScalarType output_i_torch_dtype = c10::ScalarType::Float;
        TNG_RETURN_IF_ERROR(GeDtypeToAtDtype(output_ge_dtypes[i], output_i_torch_dtype));
        at::TensorOptions option = at::TensorOptions().dtype(output_i_torch_dtype).device(at::kPrivateUse1);
        output_options_[i] = option;
      }

      for (size_t dim_index = 0U; dim_index < graph_data_->outputs_shape[i].size(); ++dim_index) {
        if (graph_data_->outputs_shape[i][dim_index] == -1) {
          output_gears_.emplace_back(OutputAffectByGear::AFFECT);
          break;
        }
      }
      if (output_gears_.size() == i) {
        output_gears_.emplace_back(OutputAffectByGear::NOAFFECT);
      } else {
        outputs_holder_[i].SetPlacement(ge::Placement::kPlacementDevice);
        outputs_holder_[i].SetDataType(output_ge_dtypes[i]);
        outputs_holder_[i].SetFormat(ge::FORMAT_ND);
        TNG_ASSERT_GE_OK(outputs_holder_[i].SetShapeDimNum(output_shapes_[i].GetDimNum()));
        for (size_t index = 0U; index < output_shapes_[i].GetDimNum(); ++index) {
          TNG_ASSERT_GE_OK(outputs_holder_[i].SetShapeDim(index, output_shapes_[i].GetDim(index)));
        }
        output_size_[i] = output_shapes_[i].GetShapeSize() * GetSizeByDataType(output_ge_dtypes[i]);
      }
    }
  }

  TNG_ASSERT(assigned_outputs.empty() || assigned_outputs.size() == outputs_holder_.size());
  outputs.clear();
  std::shared_ptr<ge::Allocator> allocator; // allocator reuse in once execute
  for (size_t i = 0U; i < output_shapes_.size(); ++i) {
    if (!assigned_outputs.empty() && assigned_outputs[i].has_value()) {
      outputs.push_back(assigned_outputs[i].value());
      if (is_first_run) {
        TNG_RETURN_IF_ERROR(AtNpuTensorToGeTensor(assigned_outputs[i].value(), outputs_holder_[i]));
      } else {
        TNG_RETURN_IF_ERROR(AssembleDataAndStorageShapeToGe(assigned_outputs[i].value(), outputs_holder_[i]));
      }
      TNG_LOG(DEBUG) << "Assemble pre-assigned output " << i << " " << DebugString(assigned_outputs[i].value())
                     << " to " << DebugString(outputs_holder_[i]);
      continue;
    }
    
    if (output_gears_[i] == OutputAffectByGear::AFFECT) {
      if (allocator == nullptr) {
        // Register allocator for GE before run, according to stream.
        allocator = AllocatorManager::GetInstance().EnsureAllocatorRegistered(stream);
        TNG_ASSERT_NOTNULL(allocator);
      }
      // 分档的要动态申请刷新
      outputs.push_back(at::empty({0}, output_options_[i])); // 占位，后面会被覆盖掉
      ge::MemBlock *block = allocator->Malloc(output_size_[i]);
      TNG_ASSERT_NOTNULL(block);
      output_gear_memblock_[i] = block;
      const static ge::Tensor::DeleteFunc kDoNothing = [](uint8_t *data) {};
      outputs_holder_[i].ResetData(static_cast<uint8_t *>(block->GetAddr()),
                                   static_cast<size_t>(output_size_[i]), kDoNothing);
      TNG_LOG(DEBUG) << "Malloc " << output_size_[i] << " for ge gear output tensor.";
    } else {
      outputs.push_back(at::empty(output_shapes_[i].GetDims(), output_options_[i]));
      auto &output_i = outputs.back();
      // 非分档全是静态
      if (is_first_run) {
        TNG_RETURN_IF_ERROR(AtTensorToGeTensor(output_i, outputs_holder_[i]));
      } else {
        TNG_RETURN_IF_ERROR(AssembleDataToGe(output_i, outputs_holder_[i]));
      }
    }
  }

  return Status::Success();
}

Status MutiGearNpuGraphExecutor::Run(const std::vector<at::Tensor> &torch_inputs,
                                     const std::vector<c10::optional<at::Tensor>> &torch_outputs,
                                     std::vector<at::Tensor> &outputs, void *stream) {
  if (stream == nullptr) {
    TNG_RETURN_IF_ERROR(GetCurrentStream(&stream));
  }
  {
    RECORD_FUNCTION("AssembleInputs", std::vector<c10::IValue>({}));
    TNG_RETURN_IF_ERROR(AssembleInputs(torch_inputs, stream));
  }
  {
    RECORD_FUNCTION("AssembleOutputs", std::vector<c10::IValue>({}));
    TNG_RETURN_IF_ERROR(AssembleOutputs(torch_outputs, outputs, stream));
  }

  if (is_first_run_) {
    TNG_ASSERT_GE_OK(graph_data_->summary->GetFeatureMemoryBaseRefreshable(fm_refreshable_));
    TNG_RETURN_IF_ERROR(AllocAndSetConstMemory(stream));
    is_first_run_ = false;
  }

  TNG_RETURN_IF_ERROR(AllocAndUpdateFeatureMemory(stream));

  {
    RECORD_FUNCTION("RunGraphWithStreamAsync", std::vector<c10::IValue>({}));
    TNG_RETURN_IF_ERROR(Session::GetInstance().RunGraph(graph_data_->id, inputs_holder_, outputs_holder_, stream));
  }

  {
    RECORD_FUNCTION("RefreshAtTensorFromGearsGeTensor", {});
    for (size_t i = 0U; i < output_gears_.size(); i++) {
      if (!torch_outputs.empty() && torch_outputs[i].has_value()) {
        // 用户指定输出不管是否gear,都用用户的shape与内存，前面已经处理
        continue;
      } else if(output_gears_[i] == OutputAffectByGear::AFFECT) {
        TNG_RETURN_IF_ERROR(MakeAtTensor(outputs_holder_[i], outputs[i],
                                          output_options_[i], output_gear_memblock_[i]));
        TNG_LOG(DEBUG) << "Refresh gears torch output " << i << " " << DebugString(outputs[i])
                        << " from ge output " << DebugString(outputs_holder_[i]);
      }
    }
  }
  TNG_LOG(INFO) << "MutiGearNpuGraphExecutor::Run graph " << graph_data_->id << " on stream " << stream
                << " successfully.";
  if (fm_refreshable_) {
    TNG_ASSERT_NOTNULL(feature_map_block_);
    feature_map_block_->Free();
    feature_map_block_ = nullptr;
  }
  return Status::Success();
}
}  // namespace tng