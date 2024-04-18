#ifndef _OPTIMIZE_AUTOSCHEDULE_MEMORY_ADAPTER_H_
#define _OPTIMIZE_AUTOSCHEDULE_MEMORY_ADAPTER_H_

#include <string>
#include "ascir.h"
#include "ascir_utils.h"
#include "graph_utils.h"

namespace optimize::autoschedule  {

using SymbolToAnchors = std::unordered_map<std::string, std::list<ge::NodeIndexIO>>;
using AnchorToSymbol = std::unordered_map<std::string, std::string>;

struct UBNode {
  UBNode(const ge::Node *src_node, int64_t output_index) : node(src_node) {
    if (src_node != nullptr) {
      index = std::to_string(output_index);
      start_time = node->GetOpDescBarePtr()->GetId();
      name = src_node->GetName();
      op_type = src_node->GetType();
    }
  }
  std::string size;
  int64_t start_time = -1;
  int64_t end_time = -1;
  std::string index;
  std::string name;
  std::string mem_type; // memory type
  std::string op_type;  // op type
  std::string graph_name;
  std::vector<size_t> reuseids;
  bool reuse = true;
  const ge::Node *node = nullptr;
};

enum class MEM_GROUP {
  GLOBAL_MEM,     // global memory
  LOCAL_MEM_IN,   // local memory used for input memory
  LOCAL_MEM_CALC, // local memory used for calculate
  LOCAL_MEM_OUT,  // local memory used for output memory
};

class MemReuse {
 public:
  explicit MemReuse(const ascir::ImplGraph &graph) : graph_(graph) {}

 private:
  int InputOper();
  int64_t GetNodeOuputMaxLife(const SymbolToAnchors &symbol_to_anchors, const ge::Node *const n, uint32_t out_index,
                              int64_t &max_node_life_time_by_symbol);
  int64_t GetNodeOuputMaxLifeBySymbol(const SymbolToAnchors &symbol_to_anchors, const ge::Node *const n,
                                      uint32_t out_index, int64_t &max_node_life_time_by_symbol);
  int64_t GetOutputSizeByIndex(const SymbolToAnchors &symbol_to_anchors, const ge::Node *const n, uint32_t out_index);

 private:
  const ascir::ImplGraph &graph_;
  SymbolToAnchors symbol_to_anchors_;
  AnchorToSymbol anchor_to_symbol_;
};

class ScheduleUtils {
 public:
  static inline ascir::ComputeType GetComputeType(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type;
  }

  static inline bool IsElewise(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_ELEWISE;
  }

  static inline bool IsElewise(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_ELEWISE;
  }

  static inline bool IsBroadcast(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_BROADCAST;
  }

  static inline bool IsBroadcast(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_BROADCAST;
  }

  static inline bool IsReduce(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_REDUCE;
  }

  static inline bool IsReduce(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_REDUCE;
  }

  static inline bool IsTranspose(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_TRANPOSE;
  }

  static inline bool IsTranspose(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_TRANPOSE;
  }

  static inline bool IsData(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_DATA;
  }

  static inline bool IsData(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_DATA;
  }

  static inline bool IsLoad(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_LOAD;
  }

  static inline bool IsLoad(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_LOAD;
  }

  static inline bool IsStore(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_STORE;
  }

  static inline bool IsStore(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_STORE;
  }

  static inline bool IsWorkspace(ascir::ComputeType compute_Type) {
    return compute_Type == ascir::COMPUTE_WORKSPACE;
  }

  static inline bool IsWorkspace(ascir::NodeView& node_view) {
    return node_view.attr.hint.compute_type == ascir::COMPUTE_WORKSPACE;
  }

  static inline bool IsGm(ascir::ComputeType compute_Type) {
    return IsData(compute_Type) || IsWorkspace(compute_Type);
  }

  static inline bool IsGm(ascir::NodeView& node_view) {
    return IsData(node_view) || IsWorkspace(node_view);
  }
};

};

#endif  // _OPTIMIZE_AUTOSCHEDULE_MEMORY_ADAPTER_H_
