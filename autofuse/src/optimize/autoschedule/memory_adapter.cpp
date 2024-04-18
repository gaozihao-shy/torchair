#include "memory_adapter.h"

#include <unordered_map>

namespace optimize::autoschedule  {

int64_t MemReuse::GetNodeOuputMaxLifeBySymbol(const SymbolToAnchors &symbol_to_anchors, const ge::Node *const n,
                                              uint32_t out_index, int64_t &max_node_life_time_by_symbol) {
  ge::NodeIndexIO out_node_index_io(n, out_index, ge::kOut);
  const int64_t n_stream_id = n->GetOpDescBarePtr()->GetStreamId();
  SymbolToAnchors::const_iterator iter =
      symbol_to_anchors.find(out_node_index_io.ToString());
  // 先初始化返回值的为该节点本身的起使生命周期
  int64_t max_node_life_time = n->GetOpDescBarePtr()->GetId();
  if (iter != symbol_to_anchors.cend()) {
    for (const auto &node_index_io : iter->second) {
      if ((node_index_io.io_type_ != ge::kIn) || (node_index_io.node_ptr_ == nullptr) ||
          (node_index_io.node_ptr_->GetOpDescBarePtr() == nullptr)) {
        continue;
      }
      /* max_node_life_time_by_symbol 返回值有使用，在函数SetOutStreamLifeTime会使用，不能赋值错误 */
      if (node_index_io.node_ptr_->GetOpDescBarePtr()->GetId() > max_node_life_time_by_symbol) {
        max_node_life_time_by_symbol = node_index_io.node_ptr_->GetOpDescBarePtr()->GetId();
        max_node_life_time = (max_node_life_time_by_symbol > max_node_life_time)
                             ? max_node_life_time_by_symbol : max_node_life_time;
//        GELOGI("Node[%s] stream[%ld] output[%u]'s life time by symbol [%ld][%ld], node_io[%s].",
//               n->GetNamePtr(), n_stream_id, out_index, max_node_life_time_by_symbol, max_node_life_time,
//               node_index_io.node_ptr_->GetNamePtr());
      }
    }
  }

//  // info日志, 打印node的生命周期
//  GELOGI("Node[%s] output[%u]'s max life time[%ld][%ld].", n->GetNamePtr(), out_index, max_node_life_time_by_symbol,
//         max_node_life_time);

  return max_node_life_time;
}

int64_t MemReuse::GetNodeOuputMaxLife(const SymbolToAnchors &symbol_to_anchors, const ge::Node *const n,
                                      uint32_t out_index, int64_t &max_node_life_time_by_symbol) {
  const int64_t max_node_life_time =
      GetNodeOuputMaxLifeBySymbol(symbol_to_anchors, n, out_index, max_node_life_time_by_symbol);
  //  GELOGD("Node[%s] output[%u]'s max life time[%ld].", n->GetNamePtr(), out_index, max_node_life_time);
  return max_node_life_time;
}

int64_t MemReuse::GetOutputSizeByIndex(const SymbolToAnchors &symbol_to_anchors, const ge::Node *const n,
                                       uint32_t out_index) {

}

int MemReuse::InputOper() {
  std::unordered_map<MEM_GROUP, std::vector<UBNode>> group;
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph_);
  if (ge::GraphUtils::GetRefMapping(graph, symbol_to_anchors_, anchor_to_symbol_)) {
//    REPORT_CALL_ERROR("E19999", "Get ref-mapping for graph %s failed", graph->GetName().c_str());
//    GELOGE(FAILED, "[Get][RefMapping] for graph %s failed.", graph->GetName().c_str());
//    return FAILED;
    return -1;
  }
  for (auto node : graph_.GetAllNodes()) {
    for (uint32_t index = 0U; index < static_cast<uint32_t>(node->GetOpDescBarePtr()->GetOutputsSize()); index++) {
      UBNode ub_node(node.get(), index);

      int64_t max_life_time = 0;
      const int64_t life_time = GetNodeOuputMaxLife(symbol_to_anchors_, node.get(), index, max_life_time);
      if (life_time > max_life_time) {
        max_life_time = life_time;
      }
      ub_node.end_time = max_life_time;

      MEM_GROUP group_id = MEM_GROUP::GLOBAL_MEM;
      if (ScheduleUtils::IsGm(ScheduleUtils::GetComputeType(node))) {
        ub_node.mem_type = "Global Memory";
        group_id = MEM_GROUP::GLOBAL_MEM;
      } else if (!ScheduleUtils::IsLoad(ScheduleUtils::GetComputeType(node))) {
        ub_node.mem_type = "Input memory in local";
        group_id = MEM_GROUP::LOCAL_MEM_IN;
      } else if (!ScheduleUtils::IsStore(ScheduleUtils::GetComputeType(node))) {
        ub_node.mem_type = "output memory in local";
        group_id = MEM_GROUP::LOCAL_MEM_OUT;
      } else {
        ub_node.mem_type = "calculate memory in local";
        group_id = MEM_GROUP::LOCAL_MEM_CALC;
      }
      ub_node.size = GetOutputSizeByIndex(symbol_to_anchors_, node.get(), index);
      group[group_id].emplace_back(ub_node);
    }

  }
}
}