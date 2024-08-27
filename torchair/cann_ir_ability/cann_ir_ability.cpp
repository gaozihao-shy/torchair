#include "graph/operator_factory.h"
#include "logger.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "torch/csrc/Exceptions.h"
#include "torch/csrc/autograd/utils/wrap_outputs.h"

namespace py = pybind11;

namespace {
constexpr uint32_t kSuccess = 0;
constexpr uint32_t kFailure = 1;
}  // namespace

namespace cann_ir_ability {

std::pair<uint32_t, py::dict> GetIRCompatAbility(const std::string &optype,
                                               const std::vector<std::string> &optional_input_names) {
  py::dict ability;
  std::map<ge::AscendString, ge::AscendString> attr_names_types;
  auto op = ge::OperatorFactory::CreateOperator("op_name", optype.c_str());
  op.BreakConnect();
  auto res = op.GetAllIrAttrNamesAndTypes(attr_names_types);
  if (res != ge::GRAPH_SUCCESS) {
    TNG_LOG(DEBUG) << "OperatorFactory op " << optype << " try to get all ir attr failed.";
    return {kFailure, ability};
  }

  py::list attr_list;
  for (auto item : attr_names_types) {
    attr_list.append(item.first.GetString());
  }

  ge::TensorDesc td;
  py::list optional_input_name_list;
  for (auto input_name : optional_input_names) {
    auto ret = op.TryGetInputDesc(input_name.c_str(), td);
    if (ret != ge::GRAPH_SUCCESS) {
      TNG_LOG(DEBUG) << "OperatorFactory op " << optype << " try to get optional_input " << input_name << " failed.";
      continue;
    }
    optional_input_name_list.append(input_name);
  }

  ability[py::cast("attr")] = attr_list;
  ability[py::cast("optional_input_names")] = optional_input_name_list;
  return {kSuccess, ability};
}
}  // namespace cann_ir_ability
