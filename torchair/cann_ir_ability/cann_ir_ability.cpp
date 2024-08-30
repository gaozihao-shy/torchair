#include "graph/operator_factory.h"
#include "logger.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "torch/csrc/Exceptions.h"
#include "torch/csrc/autograd/utils/wrap_outputs.h"

namespace py = pybind11;

namespace {
constexpr uint32_t kSuccess = 0;
constexpr uint32_t kFunExeFailure = 1;
constexpr uint32_t kNotInitCann = 2;
constexpr uint32_t kOpNotExist = 3;
}  // namespace

namespace cann_ir_ability {

std::pair<uint32_t, py::dict> GetIRCompatAbility(const std::string &optype,
                                                 const std::vector<std::string> &input_names) {
  py::dict ability;
  std::vector<ge::AscendString> all_ops;
  auto ret = ge::OperatorFactory::GetOpsTypeList(all_ops);
  if (ret != ge::GRAPH_SUCCESS) {
    TNG_LOG(DEBUG) << "OperatorFactory GetOpsTypeList failed.";
    return {kFunExeFailure, ability};
  }
  if (all_ops.size() == 0) {
    TNG_LOG(DEBUG) << "OperatorFactory GetOpsTypeList all_ops size is 0.";
    return {kNotInitCann, ability};
  }

  bool is_exist = ge::OperatorFactory::IsExistOp(optype.c_str());
  if (!is_exist) {
    TNG_LOG(DEBUG) << "OperatorFactory find op " << optype << " failed.";
    return {kOpNotExist, ability};
  }

  std::map<ge::AscendString, ge::AscendString> attr_names_types;
  auto op = ge::OperatorFactory::CreateOperator("op_name", optype.c_str());
  op.BreakConnect();
  auto res = op.GetAllIrAttrNamesAndTypes(attr_names_types);
  if (res != ge::GRAPH_SUCCESS) {
    TNG_LOG(DEBUG) << "OperatorFactory op " << optype << " try to get all ir attr failed.";
    return {kFunExeFailure, ability};
  }

  py::list attr_list;
  for (auto item : attr_names_types) {
    attr_list.append(item.first.GetString());
  }

  ge::TensorDesc td;
  py::list input_names_list;
  for (auto input_name : input_names) {
    auto ret = op.UpdateInputDesc(input_name.c_str(), td);
    if (ret != ge::GRAPH_SUCCESS) {
      TNG_LOG(DEBUG) << "OperatorFactory op " << optype << " try to get input " << input_name << " failed.";
      continue;
    }
    input_names_list.append(input_name);
  }

  ability[py::cast("attr")] = attr_list;
  ability[py::cast("input_names")] = input_names_list;
  return {kSuccess, ability};
}
}  // namespace cann_ir_ability
