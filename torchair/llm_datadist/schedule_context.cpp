/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "schedule_context.h"
#include <sstream>
#include "acl/acl_rt.h"
#include "checker.h"
#include "logger.h"
#include "llm_datadist.h"

namespace llm_datadist {
namespace {
constexpr uint32_t kSuccess = 0;
constexpr uint32_t kFailure = 1;

constexpr int32_t kRunFlagStop = 0;
constexpr int32_t kRunFlagRunning = 1;

constexpr int32_t kScheduleModeFfn = 0;
constexpr int32_t kScheduleModeAttention = 1;
constexpr uint64_t kBufAlignSize = 512;
inline uint64_t LlmAlignUp(uint64_t num, uint64_t align) {
  return ((num + align - 1) / align) * align;
}
}  // namespace
ScheduleContextHolder::ScheduleContextHolder(int32_t schedule_mode, uint32_t session_num, uint32_t micro_batch_num,
                                             uint32_t micro_batch_size, uint32_t selected_expert_num,
                                             uint32_t expert_num, uint32_t attn_to_ffn_token_size,
                                             uint32_t ffn_to_attn_token_size, uint64_t ffn_window,
                                             uint64_t ffn_window_size, uint64_t attention_window,
                                             uint64_t attention_window_size) {
  context_.common.schedule_mode = schedule_mode;
  context_.common.session_num = session_num;
  context_.common.micro_batch_num = micro_batch_num;
  context_.common.micro_batch_size = micro_batch_size;
  context_.common.selected_expert_num = selected_expert_num;
  context_.common.expert_num = expert_num;
  context_.common.attn_to_ffn_token_size = attn_to_ffn_token_size;
  context_.common.ffn_to_attn_token_size = ffn_to_attn_token_size;
  ffn_window_ = ffn_window;
  ffn_window_size_ = ffn_window_size;
  attention_window_ = attention_window;
  attention_window_size_ = attention_window_size;
}

uint64_t ScheduleContextHolder::CalcFfnTokenInfoSize() const {
  uint64_t token_info_size = sizeof(int32_t) * static_cast<uint64_t>(context_.common.selected_expert_num);
  if (ge::MulOverflow(token_info_size, static_cast<uint64_t>(context_.common.micro_batch_size), token_info_size)) {
    TNG_LOG(ERROR) << "check mul with micro_batch_size over flow failed.";
    return 0UL;
  }
  uint64_t flag_and_layer_id_size = sizeof(int32_t) * 2;
  if (ge::AddOverflow(token_info_size, flag_and_layer_id_size, token_info_size)) {
    TNG_LOG(ERROR) << "check add flag and layer id over flow failed.";
    return 0UL;
  }

  if (ge::MulOverflow(token_info_size, static_cast<uint64_t>(context_.common.micro_batch_num), token_info_size)) {
    TNG_LOG(ERROR) << "check mul with micro_batch_num over flow failed.";
    return 0UL;
  }
  if (ge::MulOverflow(token_info_size, static_cast<uint64_t>(context_.common.session_num), token_info_size)) {
    TNG_LOG(ERROR) << "check mul with session_num over flow failed.";
    return 0UL;
  }
  return token_info_size;
}

uint32_t ScheduleContextHolder::InitFfnTokenInfoBuf() const {
  std::unique_ptr<uint8_t[]> tmp_buf(new (std::nothrow) uint8_t[context_.ffn.token_info_buf_size]);
  if (tmp_buf == nullptr) {
    TNG_LOG(ERROR) << "allt token info host tmp buf failed, buf_size=" << context_.ffn.token_info_buf_size;
    return kFailure;
  }
  int32_t *tmp_buf_int = reinterpret_cast<int32_t *>(tmp_buf.get());
  for (uint32_t session_id = 0; session_id < context_.common.session_num; ++session_id) {
    for (uint32_t micro_batch_id = 0; micro_batch_id < context_.common.micro_batch_num; ++micro_batch_id) {
      // flag
      *tmp_buf_int++ = 0;
      // layer_id
      *tmp_buf_int++ = 0;
      for (uint32_t idx = 0; idx < context_.common.micro_batch_size * context_.common.selected_expert_num; ++idx) {
        // expert_id
        *tmp_buf_int++ = INT32_MAX;
      }
    }
  }
  auto token_info_buf = reinterpret_cast<void *>(static_cast<uintptr_t>(context_.ffn.token_info_buf));
  auto ret = aclrtMemcpy(token_info_buf, context_.ffn.token_info_buf_size, tmp_buf.get(),
                         context_.ffn.token_info_buf_size, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    TNG_LOG(ERROR) << "ACL memory copy token info buf failed, size_=" << context_.ffn.token_info_buf_size
                   << ", token_info_buf ptr=" << token_info_buf << ".";
    return kFailure;
  }
  return kSuccess;
}

uint32_t ScheduleContextHolder::InitFfn() {
  uint64_t token_info_size = CalcFfnTokenInfoSize();
  if (token_info_size == 0U) {
    return kFailure;
  }

  uint64_t token_info_aligned_size = LlmAlignUp(token_info_size, kBufAlignSize);
  if (token_info_aligned_size < token_info_size) {
    TNG_LOG(ERROR) << "token_info_size=" << token_info_size << " overflow after align with " << kBufAlignSize << ".";
    return kFailure;
  }
  if (ffn_window_size_ <= token_info_aligned_size) {
    TNG_LOG(ERROR) << "ffn_window_size=" << ffn_window_size_
                   << " must be > token_info_aligned_size= " << token_info_aligned_size << ".";
    return kFailure;
  }

  context_.ffn.token_info_buf = ffn_window_;
  context_.ffn.token_info_buf_size = token_info_size;
  auto ret = InitFfnTokenInfoBuf();
  if (ret != kSuccess) {
    return ret;
  }

  if (ge::AddOverflow(ffn_window_, token_info_aligned_size, context_.ffn.token_data_buf)) {
    TNG_LOG(ERROR) << "check ffn_window add token_info_size over flow failed.";
    return kFailure;
  }

  // can't calc token_data_buf_size as the data type is unknown.
  context_.ffn.token_data_buf_size = ffn_window_size_ - token_info_aligned_size;

  // calc output size
  context_.ffn.layer_ids_buf_size = sizeof(int32_t) * context_.common.session_num;
  context_.ffn.session_ids_buf_size = sizeof(int32_t) * context_.common.session_num;
  context_.ffn.micro_batch_ids_buf_size = sizeof(int32_t) * context_.common.session_num;
  context_.ffn.expert_ids_buf_size = sizeof(int32_t) * context_.common.session_num *
                                       context_.common.micro_batch_size * context_.common.selected_expert_num;

  TNG_LOG(INFO) << "Init ffn success, token_info_buf=" << context_.ffn.token_info_buf
                << ", token_info_buf_size=" << context_.ffn.token_info_buf_size
                << ", token_data_buf=" << context_.ffn.token_data_buf
                << ", token_data_buf_size=" << context_.ffn.token_data_buf_size << ".";
  return kSuccess;
}

uint64_t ScheduleContextHolder::CalcAttentionTokenInfoSize() const {
  uint64_t token_info_size = sizeof(int32_t) * static_cast<uint64_t>(context_.common.selected_expert_num);
  if (ge::MulOverflow(token_info_size, static_cast<uint64_t>(context_.common.micro_batch_size), token_info_size)) {
    TNG_LOG(ERROR) << "check mul with micro_batch_size over flow failed.";
    return 0UL;
  }

  if (ge::MulOverflow(token_info_size, static_cast<uint64_t>(context_.common.micro_batch_num), token_info_size)) {
    TNG_LOG(ERROR) << "check mul with micro_batch_num over flow failed.";
    return 0UL;
  }
  return token_info_size;
}

uint32_t ScheduleContextHolder::InitAttention() {
  uint64_t token_info_size = CalcAttentionTokenInfoSize();
  if (token_info_size == 0U) {
    return kFailure;
  }

  uint64_t token_info_aligned_size = LlmAlignUp(token_info_size, kBufAlignSize);
  if (token_info_aligned_size < token_info_size) {
    TNG_LOG(ERROR) << "token_info_size=" << token_info_size << " overflow after align with " << kBufAlignSize << ".";
    return kFailure;
  }
  if (attention_window_size_ <= token_info_aligned_size) {
    TNG_LOG(ERROR) << "attention_window_size=" << attention_window_size_
                   << " must be > token_info_aligned_size= " << token_info_aligned_size << ".";
    return kFailure;
  }

  context_.attention.token_info_buf = attention_window_;
  context_.attention.token_info_buf_size = token_info_size;
  auto ret = aclrtMemset(reinterpret_cast<void *>(static_cast<uintptr_t>(context_.attention.token_info_buf)),
                         token_info_size, '\0', token_info_size);
  if (ret != ACL_ERROR_NONE) {
    TNG_LOG(ERROR) << "ACL memset attention context to 0 failed, addr=" << context_.attention.token_info_buf
                   << ", size=" << token_info_size << ".";
    return kFailure;
  }
  if (ge::AddOverflow(attention_window_, token_info_aligned_size, context_.attention.token_data_buf)) {
    TNG_LOG(ERROR) << "check attention_window add token_info_size over flow failed.";
    return kFailure;
  }
  // can't calc token_data_buf_size as the data type is unknown.
  context_.attention.token_data_buf_size = attention_window_size_ - token_info_aligned_size;
  // init to micro_batch_num - 1, scheduler will scan from (micro_batch_id + 1) % micro_batch_num.
  context_.attention.micro_batch_id = context_.common.micro_batch_num - 1U;
  TNG_LOG(INFO) << "Init attention success, token_info_buf=" << context_.attention.token_info_buf
                << ", token_info_buf_size=" << context_.attention.token_info_buf_size
                << ", token_data_buf=" << context_.attention.token_data_buf
                << ", token_data_buf_size=" << context_.attention.token_data_buf_size
                << ", micro_batch_id=" << context_.attention.micro_batch_id << ".";
  return kSuccess;
}

uint32_t ScheduleContextHolder::Init() {
  if (init_flag_) {
    TNG_LOG(INFO) << "Already been initialized, does not need to be initialized again.";
    return kSuccess;
  }
  TNG_LOG(INFO) << "Init begin, schedule_mode=" << context_.common.schedule_mode
                << ", session_num=" << context_.common.session_num
                << ", micro_batch_num=" << context_.common.micro_batch_num
                << ", micro_batch_size=" << context_.common.micro_batch_size
                << ", selected_expert_num=" << context_.common.selected_expert_num << ", ffn_window=" << ffn_window_
                << ", ffn_window_size=" << ffn_window_size_ << ", attention_window=" << attention_window_
                << ", attention_window_size_=" << attention_window_size_ << ".";
  if (!CheckParams()) {
    return kFailure;
  }
  uint32_t ret = kSuccess;
  if (context_.common.schedule_mode == kScheduleModeFfn) {
    ret = InitFfn();
  } else if (context_.common.schedule_mode == kScheduleModeAttention) {
    ret = InitAttention();
  }
  if (ret != kSuccess) {
    return ret;
  }
  context_.control.run_flag = kRunFlagRunning;
  ret = AllocAndAssignDevMem();
  if (ret != kSuccess) {
    return ret;
  }
  init_flag_ = true;
  TNG_LOG(INFO) << "init success.";
  return kSuccess;
}

uint32_t ScheduleContextHolder::AllocAndAssignDevMem() {
  auto allocator = c10::GetAllocator(c10::DeviceType::PrivateUse1);
  if (context_.common.schedule_mode == kScheduleModeFfn) {
    uint64_t layer_id_buf_size_align_up = LlmAlignUp(context_.ffn.layer_ids_buf_size, kBufAlignSize);
    uint64_t expert_buf_size_align_up = LlmAlignUp(context_.ffn.expert_ids_buf_size, kBufAlignSize);
    // session_ids_buf and micro_batch_ids_buf size is same as layer_id_buf, so multiply 3.
    workspace_size_ = layer_id_buf_size_align_up * 3UL + expert_buf_size_align_up;

    workspace_dev_ptr_ = allocator->allocate(workspace_size_);
    uintptr_t workspace_addr = reinterpret_cast<uintptr_t>(workspace_dev_ptr_.get());
    if (workspace_addr == 0UL) {
      TNG_LOG(ERROR) << "alloc workspace failed, workspace_size_=" << workspace_size_ << ".";
      return kFailure;
    }
    context_.ffn.layer_ids_buf = workspace_addr;
    context_.ffn.session_ids_buf = context_.ffn.layer_ids_buf + layer_id_buf_size_align_up;
    context_.ffn.micro_batch_ids_buf = context_.ffn.session_ids_buf + layer_id_buf_size_align_up;
    context_.ffn.expert_ids_buf = context_.ffn.micro_batch_ids_buf + layer_id_buf_size_align_up;

    TNG_LOG(INFO) << "alloc and assign ffn dev mem success, layer_ids_buf=" << context_.ffn.layer_ids_buf
                  << ", layer_ids_buf_size=" << context_.ffn.layer_ids_buf_size
                  << ", session_ids_buf=" << context_.ffn.session_ids_buf
                  << ", session_ids_buf_size=" << context_.ffn.session_ids_buf_size
                  << ", micro_batch_ids_buf=" << context_.ffn.micro_batch_ids_buf
                  << ", micro_batch_ids_buf_size=" << context_.ffn.micro_batch_ids_buf_size
                  << ", expert_ids_buf=" << context_.ffn.expert_ids_buf
                  << ", expert_ids_buf_size=" << context_.ffn.expert_ids_buf_size << ".";
  }

  context_dev_ptr_ = allocator->allocate(sizeof(ScheduleContext));
  if (context_dev_ptr_.get() == nullptr) {
    TNG_LOG(ERROR) << "alloc schedule context dev mem failed, size_=" << sizeof(ScheduleContext) << ".";
    return kFailure;
  }
  auto ret = aclrtMemcpy(context_dev_ptr_.get(), sizeof(ScheduleContext), &context_, sizeof(ScheduleContext),
                         ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    TNG_LOG(ERROR) << "ACL memory copy schedule context to dev failed, size_=" << sizeof(ScheduleContext)
                   << ", dev ptr=" << context_dev_ptr_.get() << ".";
    return kFailure;
  }

  return kSuccess;
}

bool ScheduleContextHolder::CheckFfnParams() const {
  if (ffn_window_ == 0UL) {
    TNG_LOG(ERROR) << "check ffn param failed, ffn_window can't be 0.";
    return false;
  }
  if (ffn_window_size_ == 0UL) {
    TNG_LOG(ERROR) << "check ffn param failed, ffn_window_size can't be 0.";
    return false;
  }
  return true;
}

bool ScheduleContextHolder::CheckAttentionParams() const {
  if (attention_window_ == 0UL) {
    TNG_LOG(ERROR) << "check attention param failed, ffn_window can't be 0.";
    return false;
  }
  if (attention_window_size_ == 0UL) {
    TNG_LOG(ERROR) << "check attention param failed, ffn_window_size can't be 0.";
    return false;
  }
  return true;
}

bool ScheduleContextHolder::CheckParams() const {
  if ((context_.common.session_num == 0U) || (context_.common.micro_batch_num == 0U) ||
      (context_.common.micro_batch_size == 0U) || (context_.common.selected_expert_num == 0U) ||
      (context_.common.expert_num == 0U)) {
    TNG_LOG(ERROR) << "session_num[" << context_.common.session_num << "], micro_batch_num["
                   << context_.common.micro_batch_num << "], micro_batch_size[" << context_.common.micro_batch_size
                   << "], selected_expert_num[ " << context_.common.selected_expert_num << "], expert_num[ "
                   << context_.common.expert_num << "] can't be 0.";
    return false;
  }

  if ((context_.common.attn_to_ffn_token_size % kBufAlignSize) != 0U) {
    TNG_LOG(ERROR) << "attn_to_ffn_token_size[" << context_.common.attn_to_ffn_token_size << "] must be align with "
                   << kBufAlignSize << ".";
    return false;
  }
  if ((context_.common.ffn_to_attn_token_size % kBufAlignSize) != 0U) {
    TNG_LOG(ERROR) << "ffn_to_attn_token_size[" << context_.common.ffn_to_attn_token_size << "] must be align with "
                   << kBufAlignSize << ".";
    return false;
  }

  if (context_.common.schedule_mode == kScheduleModeFfn) {
    return CheckFfnParams();
  } else if (context_.common.schedule_mode == kScheduleModeAttention) {
    return CheckAttentionParams();
  } else {
    TNG_LOG(ERROR) << "check schedule_mode=" << context_.common.schedule_mode << " failed, only support ["
                   << kScheduleModeFfn << ", " << kScheduleModeAttention << "] now.";
    return false;
  }
}

uint32_t ScheduleContextHolder::StopSchedule() {
  context_.control.run_flag = kRunFlagStop;
  size_t offset = offsetof(ScheduleContext::ControlArea, run_flag) + offsetof(ScheduleContext, control);
  auto ret = aclrtMemcpy(static_cast<uint8_t *>(context_dev_ptr_.get()) + offset, sizeof(context_.control.run_flag),
                         &context_.control.run_flag, sizeof(context_.control.run_flag), ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    TNG_LOG(ERROR) << "Copy schedule context run flag to dev failed, size_=" << sizeof(context_.control.run_flag)
                   << ", offset=" << offset << ".";
    return kFailure;
  }
  return kSuccess;
}

std::pair<uint32_t, at::Tensor> ScheduleContextHolder::GetContextTensor() const {
  if (!init_flag_) {
    return std::make_pair(kFailure, at::Tensor());
  }
  uintptr_t context_ptr = reinterpret_cast<uintptr_t>(context_dev_ptr_.get());
  auto ret = AsTorchTensor(std::vector<int64_t>{sizeof(ScheduleContext)}, static_cast<int32_t>(TorchDataType::kInt8),
                           {context_ptr});
  if (ret.first != 0) {
    return std::make_pair(ret.first, at::Tensor());
  }
  if (ret.second.size() != 1U) {
    TNG_LOG(ERROR) << "expect only one tensor, but got " << ret.second.size() << " tensors.";
    return std::make_pair(kFailure, at::Tensor());
  }
  return std::make_pair(kSuccess, std::move(ret.second[0]));
}

uint32_t ScheduleContextHolder::GetScheduleContextFromDev(ScheduleContext &context) const {
  auto dev_ptr = context_dev_ptr_.get();
  if (dev_ptr == nullptr) {
    TNG_LOG(ERROR) << "schedule context dev ptr is invalid!";
    return kFailure;
  }
  auto ret = aclrtMemcpy(&context, sizeof(ScheduleContext), context_dev_ptr_.get(), sizeof(ScheduleContext),
                         ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != ACL_ERROR_NONE) {
    TNG_LOG(ERROR) << "Copy schedule context to host failed, size=" << sizeof(ScheduleContext) << ".";
    return kFailure;
  }
  return kSuccess;
}

std::string ScheduleContextHolder::GetScheduleContextInfo() const {
  if (!init_flag_) {
    return "Error: schedule context is not inited!";
  }
  ScheduleContext tmp_context{};
  auto ret = GetScheduleContextFromDev(tmp_context);
  if (ret != kSuccess) {
    TNG_LOG(ERROR) << "Get schedule context from device failed, dev ptr=" << context_dev_ptr_.get() << ".";
    return "Error: copy schedule context to host failed, error=" + std::to_string(ret);
  }
  return ToString(tmp_context);
}

std::string ScheduleContextHolder::ToString(const ScheduleContext &context) {
  std::stringstream ss;
  ss << "schedule context: schedule_mode=" << context.common.schedule_mode
     << ", session_num=" << context.common.session_num << ", micro_batch_num=" << context.common.micro_batch_num
     << ", micro_batch_size=" << context.common.micro_batch_size
     << ", selected_expert_num=" << context.common.selected_expert_num << ", expert_num=" << context.common.expert_num
     << ", attn_to_ffn_token_size=" << context.common.attn_to_ffn_token_size
     << ", ffn_to_attn_token_size=" << context.common.ffn_to_attn_token_size
     << ", run_flag=" << context.control.run_flag;
  if (context.common.schedule_mode == kScheduleModeFfn) {
    ss << ", ffn info: token_info_buf=" << context.ffn.token_info_buf
       << ", token_info_buf_size=" << context.ffn.token_info_buf_size
       << ", token_data_buf=" << context.ffn.token_data_buf
       << ", token_data_buf_size=" << context.ffn.token_data_buf_size << ", polling_index=" << context.ffn.polling_index
       << ", layer_ids_buf=" << context.ffn.layer_ids_buf << ", layer_ids_buf_size=" << context.ffn.layer_ids_buf_size
       << ", session_ids_buf=" << context.ffn.session_ids_buf
       << ", session_ids_buf_size=" << context.ffn.session_ids_buf_size
       << ", micro_batch_ids_buf=" << context.ffn.micro_batch_ids_buf
       << ", micro_batch_ids_buf_size=" << context.ffn.micro_batch_ids_buf_size
       << ", expert_ids_buf=" << context.ffn.expert_ids_buf
       << ", expert_ids_buf_size=" << context.ffn.expert_ids_buf_size << ", out_num=" << context.ffn.out_num << ";";
  } else if (context.common.schedule_mode == kScheduleModeAttention) {
    ss << ", attention info: token_info_buf=" << context.attention.token_info_buf
       << ", token_info_buf_size=" << context.attention.token_info_buf_size
       << ", token_data_buf=" << context.attention.token_data_buf
       << ", token_data_buf_size=" << context.attention.token_data_buf_size
       << ", micro_batch_id=" << context.attention.micro_batch_id << ";";
  }
  return ss.str();
}
}  // namespace llm_datadist