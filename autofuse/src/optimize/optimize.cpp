#include "optimize.h"

#include "ascir_ops.h"
#include "autoschedule/autoschedule.h"

using namespace ascir;
using namespace optimize;

Optimizer::Optimizer(const OptimizerOptions &options) {}

int Optimizer::Optimize(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &optimize_graphs) {
  // 对dtype和stride的推导要放在原图上
  // 这样原图自身才是dtype和stirde连续的
  // 这一步本身不是优化而是图的完整性准备。
  int ret = this->InferOutput(graph);
  if (ret != 0) {
    return ret;
  }

  ascir::ImplGraph optimize_graph(graph.GetName().c_str());
  optimize_graph.CopyFrom(graph);

  ret = this->GetApiInfo(graph, optimize_graph);
  if (ret != 0) {
    return ret;
  }

  ret = this->AutoScheduler(graph, optimize_graph, optimize_graphs);
  if (ret != 0) {
    return ret;
  }

  ret = this->BufQueAlloc(graph, optimize_graphs);
  if (ret != 0) {
    return ret;
  }
  return 0;
}

static void NopInferOutput(ascir::NodeView &node) {}

static void ElemwiseUniaryInferOutput(ascir::NodeView &node) {
  node.outputs[0].dtype = (ge::DataType)node.inputs[0]->dtype;
  node.outputs[0].axis = node.inputs[0]->axis();
  node.outputs[0].repeats = node.inputs[0]->repeats();
  node.outputs[0].strides = node.inputs[0]->strides();
}

static void LoadInferOutput(ascir::NodeView &node) {
  node.outputs[0].dtype = (ge::DataType)node.inputs[0]->dtype;
}

static void StoreInferOutput(ascir::NodeView &node) {
  node.outputs[0].dtype = (ge::DataType)node.inputs[0]->dtype;
}

int Optimizer::InferOutput(ascir::HintGraph &graph) {
  const map<std::string, std::function<void(NodeView&)>> infer_funcs = {
    {ops::Data::Type, &NopInferOutput},
    {ops::Output::Type, &NopInferOutput},
    {ops::Load::Type, &LoadInferOutput},
    {ops::Store::Type, &StoreInferOutput},
    {ops::Abs::Type, &ElemwiseUniaryInferOutput}
  };

  for (auto node : graph.GetAllNodes()) {
    auto it = infer_funcs.find(node->GetType().c_str());
    if (it != infer_funcs.end()) {
      it->second(node);
    }
  }

  return 0;
}

static void DataGetApiInfo(ascir::NodeView &node) {
  node.attr.api.type = API_TYPE_BUFFER;
  node.attr.api.unit = UNIT_NONE;
}

static void VectorGetApiInfo(ascir::NodeView &node) {
  node.attr.api.type = API_TYPE_COMPUTE;
  node.attr.api.unit = UNIT_VECTOR;
}

static void MteGetApiInfo(ascir::NodeView &node) {
  node.attr.api.type = API_TYPE_COMPUTE;
  node.attr.api.unit = UNIT_MTE;
}

int Optimizer::GetApiInfo(const ascir::HintGraph &graph, ascir::ImplGraph &optimize_graph) {
  const map<std::string, std::function<void(NodeView &)>> get_funcs = {
    {ops::Data::Type, &DataGetApiInfo},
    {ops::Output::Type, &DataGetApiInfo},
    {ops::Load::Type, &MteGetApiInfo},
    {ops::Store::Type, &MteGetApiInfo},
    {ops::Abs::Type, &VectorGetApiInfo}
  };

  for (auto node : graph.GetAllNodes()) {
    auto it = get_funcs.find(node->GetType().c_str());
    if (it!= get_funcs.end()) {
      it->second(node);
    }
  }
  return 0;
}

int Optimizer::AutoScheduler(const ascir::HintGraph& graph, const ascir::ImplGraph& optimizer_graph, std::vector<ascir::ImplGraph> &impl_graphs) {
  auto& impl1 = impl_graphs.emplace_back(ascir::ImplGraph((optimizer_graph.GetName() + "_tiling1").c_str()));
  impl1.CopyFrom(optimizer_graph);
  auto scheduler = autoschedule::AutoSchedule(optimizer_graph, impl_graphs);
  scheduler.DoAutoSchedule();
  return 0;
}

int Optimizer::BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &optimize_graphs) {
  return 0;
}
