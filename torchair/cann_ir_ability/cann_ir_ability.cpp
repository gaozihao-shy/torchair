#include "graph/operator_factory.h"
#include "logger.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "torch/csrc/Exceptions.h"
#include "torch/csrc/autograd/utils/wrap_outputs.h"

#define IR_INFO_LENS 3

namespace py = pybind11;

namespace {
  enum class IrElement {
    kRequireInput,
    kOptionalInput,
    kDynamicInput,
    kRequireAttr,
    kOptionalAttr,
    kRequireOutput,
    kDynamicOutput,
    kMaxIrElement,
  };
}

namespace cann_ir_ability {

std::pair<std::string, py::dict> GetIRCompatAbility(
    const std::string &optype, const std::vector<std::vector<std::tuple<int64_t, std::string>>> &ir) noexcept {
  py::dict ability;
  bool is_exist = ge::OperatorFactory::IsExistOp(optype.c_str());
  if (!is_exist) {
    std::string error_msg =
        "OperatorFactory find op optype " + optype + " failed, maybe you need upgrade cann version.";
    return {error_msg, ability};
  }

  std::map<ge::AscendString, ge::AscendString> attr_names_types;
  auto op = ge::OperatorFactory::CreateOperator("op_name", optype.c_str());
  auto res = op.GetAllIrAttrNamesAndTypes(attr_names_types);
  if (res != ge::GRAPH_SUCCESS) {
    std::string error_msg =
        "OperatorFactory op " + optype + " , GetAllIrAttrNamesAndTypes failed.";
    return {error_msg, ability};
  }

  py::list attr_list;
  for (auto item : attr_names_types) {
    attr_list.append(item.first.GetString());
  }

  if (ir.size() != IR_INFO_LENS) {
    std::string error_msg =
        "ir size need equal 3, expect indexed input, attr, output, but ir size is " + std::to_string(ir.size());
    return {error_msg, ability};
  }

  ge::TensorDesc td;
  py::list optional_input_names;
  for (auto input_info : ir[0]) {
    int64_t input_type;
    std::string input_name;
    std::tie(input_type, input_name) = input_info;
    if (input_type != static_cast<int64_t>(IrElement::kOptionalInput)) {
      continue;
    }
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
