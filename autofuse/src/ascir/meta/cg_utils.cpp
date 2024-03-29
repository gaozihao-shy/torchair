/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "cg_utils.h"
#include "node_utils_ex.h"
namespace ascir {
namespace cg {
namespace {
thread_local CgContext *t_context = nullptr;

int64_t GenNextExecId(const ge::ComputeGraphPtr &graph) {
  if (graph == nullptr) {
    throw std::invalid_argument("Invalid graph");
  }
  static const std::string kExecIdKey = "cg.ExecId";
  auto id = graph->GetExtAttr<int64_t>(kExecIdKey);
  if (id == nullptr) {
    graph->SetExtAttr(kExecIdKey, static_cast<int64_t>(1));
    return 0;
  }
  return (*id)++;
}
}  // namespace

CgContext *CgContext::GetThreadLocalContext() {
  return t_context;
}
void CgContext::SetThreadLocalContext(CgContext *context) {
  t_context = context;
}
const std::vector<Axis> &CgContext::GetLoopAxes() const {
  return loop_axes_;
}
void CgContext::SetLoopAxes(std::vector<Axis> axes) {
  loop_axes_ = std::move(axes);
  loop_axis_ids_cache_.clear();
  loop_axis_ids_cache_.reserve(loop_axes_.size());
  for (const auto &axis : loop_axes_) {
    loop_axis_ids_cache_.emplace_back(axis.id);
  }
}
const std::vector<AxisId> &CgContext::GetLoopAxisIds() const {
  return loop_axis_ids_cache_;
}
LoopGuard::~LoopGuard() {
  CgContext::SetThreadLocalContext(nullptr);
}
LoopGuard::LoopGuard(std::vector<Axis> axes) {
  CgContext::SetThreadLocalContext(&context);
  context.SetLoopAxes(std::move(axes));
}

void AddToGraphFollowOp(const ge::Operator &op, ge::Operator &new_op) {
  auto node = ge::NodeUtilsEx::GetNodeFromOperator(op);
  if (node == nullptr) {
    throw std::invalid_argument(
        "The input node should be created by bg::Function, "
        "the input node may be created from ops::OpType");
  }
  auto graph = node->GetOwnerComputeGraph();
  auto new_node = graph->AddNode(ge::OpDescUtils::GetOpDescFromOperator(new_op));
  auto tmp_new_op = ge::OpDescUtils::CreateOperatorFromNode(new_node);
  std::swap(tmp_new_op, new_op);
}
int64_t GenNextExecId(const ge::Operator &op) {
  auto node = ge::NodeUtilsEx::GetNodeFromOperator(op);
  if (node == nullptr) {
    throw std::invalid_argument(
        "The input node should be created by bg::Function, "
        "the input node may be created from ops::OpType");
  }
  return GenNextExecId(node->GetOwnerComputeGraph());
}
int64_t GenNextExecId(const Graph &graph) {
  return GenNextExecId(ge::GraphUtilsEx::GetComputeGraph(graph));
}
}  // namespace cg
}  // namespace ascir