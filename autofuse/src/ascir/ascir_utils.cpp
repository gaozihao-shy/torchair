#include "ascir_utils.h"

#include <sstream>
// #include "ge/ge_ir_build.h"

using namespace ascir::utils;

void ascir::utils::DumpGraph(const ascir::Graph &graph, const std::string &name) {
  // ge::aclgrphDumpGraph(graph, name.c_str(), name.size());
}

std::string DtypeToStr(ge::DataType dtype) {
  const char *TypeName[] = {
    [ge::DT_FLOAT] = "float32",
    [ge::DT_FLOAT16] = "float16",
  };

  if (dtype >= sizeof(TypeName) / sizeof(TypeName[0])) {
      return "unknown";
  }
  return TypeName[dtype];
};

std::string SizeExprStr(const ascir::Graph &graph, const ascir::SizeExpr &size_expr) {
  std::stringstream ss;

  if (size_expr.nums.size() == 0) {
    ss << "1";
  } else {
    ss << graph.size_var[size_expr.nums[0]].name;
    for (int i = 1; i < size_expr.nums.size(); ++i) {
      ss << "*" << graph.size_var[size_expr.nums[i]].name;
    }
  }

  for (auto den : size_expr.dens) {
    ss << "/" << graph.size_var[den].name;
  }

  return ss.str();
}

std::string ascir::utils::DebugStr(ascir::Graph &graph) {
  std::stringstream ss;

  ge::AscendString graph_name;
  graph.GetName(graph_name);
  ss << "Graph: " << graph_name.GetString() << std::endl;

  ss << "Sizes:" << std::endl;
  for (auto size_var : graph.size_var()) {
    if (size_var.type == size_var.SIZE_TYPE_VAR) {
      ss << "  " << size_var.name << ": VAR" << std::endl;
    } else {
      ss << "  " << size_var.name << ": CONST(" << size_var.value << ")" << std::endl;
    }
  }

  ss << "Axis:" << std::endl;
  for (auto axis : graph.axis()) {
    ss << "  " << axis.name << ": " << SizeExprStr(graph, axis.size) << ", ";

    const char *axis_type_str[] = {
        [Axis::AXIS_TYPE_ORIGINAL] = "ORIGINAL",    [Axis::AXIS_TYPE_BLOCK_OUTER] = "BLOCK_OUT",
        [Axis::AXIS_TYPE_BLOCK_INNER] = "BLOCK_IN", [Axis::AXIS_TYPE_TILE_OUTER] = "TILE_OUT",
        [Axis::AXIS_TYPE_TILE_INNER] = "TILE_IN",   [Axis::AXIS_TYPE_MERGED] = "MERGED"};
    ss << axis_type_str[axis.type];

    if (axis.from.size() > 0) {
      ss << ", from: ";
      for (auto from_axis : axis.from) {
        ss << graph.axis[from_axis].name << ", ";
      }
    }

    ss << std::endl;
  }

  ss << "Nodes:" << std::endl;
  for (auto node : graph.GetAllNodes()) {
    // Node name and exec_order
    ss << "  " << node->GetName() << ": " << node->GetType() << " (" << node.attr.sched.exec_order << ")" << std::endl;

    // Node sched axis
    ss << "    .axis = "
       << "{";
    for (auto axis_id : node.attr.sched.axis()) {
      ss << graph.axis[axis_id].name << ", ";
    }
    ss << "}" << std::endl;

    // Node inputs
    for (int i = 0; i < node->GetAllInDataAnchorsSize(); i++) {
      auto in_anchor = node->GetInDataAnchor(i);
      auto input_name = node->GetOpDesc()->GetInputNameByIndex(in_anchor->GetIdx());

      if (in_anchor->GetPeerOutAnchor() == nullptr) {
        ss << "    ." << input_name << " = " << "(nil)" << std::endl;
      } else {
        auto peer = in_anchor->GetPeerOutAnchor();
        auto peer_name = peer->GetOwnerNode()->GetName();
        auto peer_output_name = peer->GetOwnerNode()->GetOpDesc()->GetOutputNameByIndex(peer->GetIdx());
        ss << "    ." << input_name << " = " << peer_name << "." << peer_output_name << std::endl;
      }
    }

    // Node outputs
    for (int i = 0; i < node->GetAllOutDataAnchorsSize(); i++) {
      auto output_name = node->GetOpDesc()->GetOutputNameByIndex(i);

      auto dtype = node->GetOpDesc()->GetOutputDescPtr(i)->GetDataType();
      ss << "    ." << output_name << ".dtype = " << DtypeToStr(dtype) << std::endl;

      ss << "    ." << output_name << ".axis = "
         << "{";
      for (auto axis_id : node.outputs[i].axis()) {
        ss << graph.axis[axis_id].name << ", ";
      }
      ss << "}" << std::endl;

      ss << "    ." << output_name << ".repeats = "
         << "{";
      for (auto repeat : node.outputs[i].repeats()) {
        ss << SizeExprStr(graph, repeat) << ", ";
      }
      ss << "}" << std::endl;

      ss << "    ." << output_name << ".strides = "
         << "{";
      for (auto stride : node.outputs[i].strides()) {
        ss << SizeExprStr(graph, stride) << ", ";
      }
      ss << "}" << std::endl;
    }
  }

  return ss.str();
}
