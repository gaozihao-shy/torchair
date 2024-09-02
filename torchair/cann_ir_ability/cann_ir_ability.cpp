#include "graph/operator_factory.h"
#include "logger.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "torch/csrc/Exceptions.h"
#include "torch/csrc/autograd/utils/wrap_outputs.h"

namespace py = pybind11;
namespace cann_ir_ability {

std::pair<std::string, py::dict> GetIRCompatAbility(const std::string &optype,
                                                    const std::vector<std::string> &ir_optional_inputs) noexcept {
  py::dict ability;
  std::vector<ge::AscendString> all_ops;
  auto ret = ge::OperatorFactory::GetOpsTypeList(all_ops);
  if (ret != ge::GRAPH_SUCCESS) {
    return {"Call get_ir_compat_ability inner error, OperatorFactory GetOpsTypeList failed.", ability};
  }
  if (all_ops.size() == 0) {
    return {"Call get_ir_compat_ability find ir list size is 0, maybe you need set npu device frist.", ability};
  }

  bool is_exist = ge::OperatorFactory::IsExistOp(optype.c_str());
  if (!is_exist) {
    TNG_LOG(DEBUG) << "OperatorFactory find op " << optype << " failed.";
    std::string error_msg =
        "Call get_ir_compat_ability failed, unsupport optype " + optype + " , maybe you need upgrade cann version.";
    return {error_msg, ability};
  }

  std::map<ge::AscendString, ge::AscendString> attr_names_types;
  auto op = ge::OperatorFactory::CreateOperator("op_name", optype.c_str());
  op.BreakConnect();
  auto res = op.GetAllIrAttrNamesAndTypes(attr_names_types);
  if (res != ge::GRAPH_SUCCESS) {
    TNG_LOG(DEBUG) << "OperatorFactory op " << optype << " try to get all ir attr failed.";
    return {"Call get_ir_compat_ability inner error, set env variable TNG_LOG_LEVEL=0 of more details.", ability};
  }

  py::list attr_list;
  for (auto item : attr_names_types) {
    attr_list.append(item.first.GetString());
  }

  ge::TensorDesc td;
  py::list optional_input_names;
  for (auto input_name : ir_optional_inputs) {
    auto ret = op.UpdateInputDesc(input_name.c_str(), td);
    if (ret != ge::GRAPH_SUCCESS) {
      TNG_LOG(DEBUG) << "OperatorFactory op " << optype << " try to get input " << input_name << " failed.";
      continue;
    }
    optional_input_names.append(input_name);
  }

  ability[py::cast("attr")] = attr_list;
  ability[py::cast("optional_inputs")] = optional_input_names;
  return {"", ability};
}
}  // namespace cann_ir_ability
