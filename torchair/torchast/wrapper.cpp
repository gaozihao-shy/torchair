#include <atomic>
#include <iostream>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Python.h"
#include "pybind11/chrono.h"
#include "pybind11/complex.h"
#include "pybind11/functional.h"
#include "pybind11/stl.h"

#include "api.h"
#include "ast.h"
#include "op.h"

namespace py = pybind11;
namespace torchast {
PYBIND11_MODULE(_torchast, m) {
  // 绑定 Context 类
  py::class_<torchast::Context>(m, "Context")
      .def(py::init<>())                                           // 绑定构造函数
      .def("Add", &torchast::Context::Add)                         // 绑定 Add 方法
      .def("Get", &torchast::Context::Get)                         // 绑定 Get 方法
      .def("GetTensors", &torchast::Context::GetAstOpArgsTensors)  // 绑定 GetTensors 方法
      .def("getAstHandle", &torchast::Context::getAstHandle)       // 绑定 getAstHandle 方法
      .def("setAstHandle", &torchast::Context::setAstHandle);      // 绑定 setAstHandle 方法

  // 绑定 NullContext 类
  py::class_<torchast::NullContext>(m, "NullContext")
      .def(py::init<>())                         // 绑定构造函数
      .def("Add", &torchast::NullContext::Add)   // 绑定重写的 Add 方法
      .def("Get", &torchast::NullContext::Get);  // 绑定重写的 Get 方法

  // 绑定 ContextManager 类
  py::class_<ContextManager>(m, "ContextManager")
      .def_static("GetInstance", &torchast::ContextManager::GetInstance,
                  py::return_value_policy::reference)                                  // 绑定单例方法
      .def("Get", &torchast::ContextManager::Get, py::return_value_policy::reference)  // 绑定 Get 方法
      .def("CreateContext", &torchast::ContextManager::CreateContext)                  // 绑定 CreateContext 方法
      .def("DestroyContext", &torchast::ContextManager::DestroyContext);               // 绑定 DestroyContext 方法

  // torchast
  (void)m.def("CreateContext", &torchast::CreateContext);
  (void)m.def("DestroyContext", &torchast::DestroyContext);
  (void)m.def("GetTensorDtype", &torchast::GetTensorDtype);
  (void)m.def("GetTensorDimNum", &torchast::GetTensorDimNum);
  (void)m.def("GetTensorDims", &torchast::GetTensorDims);

  // ast_api
  (void)m.def("CreateTensor", &torchast_api::CreateTensor);
  (void)m.def("Init", &torchast_api::Init, py::arg("SocVersion") = "");
  (void)m.def("BeginFunction", &torchast_api::BeginFunction);
  (void)m.def("EndFunction", &torchast_api::EndFunction);
  (void)m.def("AstSetCubeTileShapes", &torchast_api::AstSetCubeTileShapes);
  (void)m.def("AstSetVecTileShapes", &torchast_api::AstSetVecTileShapes);
  (void)m.def("Compile", &torchast_api::Compile);
  (void)m.def("GetWorkspaceSize", &torchast_api::GetWorkspaceSize);
  (void)m.def("Assign", &torchast_api::Assign);
  (void)m.def("Run", &torchast_api::Run);
  (void)m.def("AstFinalize", &torchast_api::AstFinalize);

  // ast_op
  py::class_<ascend::RoPETileShapeConfig>(m, "RoPETileShapeConfig")
      .def(py::init<>())  // 默认构造函数
      .def_readwrite("TwoDimsTileShape", &ascend::RoPETileShapeConfig::TwoDimsTileShape)
      .def_readwrite("ThreeDimsTileShape", &ascend::RoPETileShapeConfig::ThreeDimsTileShape)
      .def_readwrite("FourDimsTileShape", &ascend::RoPETileShapeConfig::FourDimsTileShape)
      .def_readwrite("FiveDimsTileShape", &ascend::RoPETileShapeConfig::FiveDimsTileShape);

  py::class_<ascend::Matrix::BMMTileShapeConfig>(m, "BMMTileShapeConfig")
      .def(py::init<>())  // 默认构造函数
      .def_readwrite("MatATileShape", &ascend::Matrix::BMMTileShapeConfig::MatATileShape)
      .def_readwrite("MatBTileShape", &ascend::Matrix::BMMTileShapeConfig::MatBTileShape)
      .def_readwrite("InnerTileShape", &ascend::Matrix::BMMTileShapeConfig::InnerTileShape)
      .def_readwrite("MatCTileShape", &ascend::Matrix::BMMTileShapeConfig::MatCTileShape);

  // 绑定枚举类
  py::enum_<ascend::Comm::HcclReduceType>(m, "HcclReduceType")
      .value("HCCL_REDUCE_ADD", ascend::Comm::HcclReduceType::HCCL_REDUCE_ADD)
      .value("HCCL_REDUCE_MAX", ascend::Comm::HcclReduceType::HCCL_REDUCE_MAX)
      .value("HCCL_REDUCE_MIN", ascend::Comm::HcclReduceType::HCCL_REDUCE_MIN)
      .export_values();  // 导出枚举值到 Python 的命名空间


  (void)m.def("View", &torchast::View);

  (void)m.def("Transpose", &torchast::Transpose);
  (void)m.def("Cast", &torchast::Cast);
  (void)m.def("Floor", &torchast::Floor);
  (void)m.def("Round", &torchast::Round);
  (void)m.def("Exp", &torchast::Exp);
  (void)m.def("Sqrt", &torchast::Sqrt);
  (void)m.def("Reciprocal", &torchast::Reciprocal);
  (void)m.def("Reshape", &torchast::Reshape);
  (void)m.def("LogicalNot", &torchast::LogicalNot);
  (void)m.def("Duplicate", &torchast::Duplicate);
  (void)m.def("Gather", &torchast::Gather);
  (void)m.def("GatherElement", &torchast::GatherElement);
  (void)m.def("IndexPut", &torchast::IndexPut);
  (void)m.def("RowSumExpand", &torchast::RowSumExpand);
  (void)m.def("RowMaxExpand", &torchast::RowMaxExpand);
  (void)m.def("RowSumSingle", &torchast::RowSumSingle);
  (void)m.def("RowMaxSingle", &torchast::RowMaxSingle);
  (void)m.def("Compact", &torchast::Compact);
  (void)m.def("Add", &torchast::Add);
  (void)m.def("Sub", &torchast::Sub);
  (void)m.def("Div", &torchast::Div);
  (void)m.def("Mul", &torchast::Mul);
  (void)m.def("Unsqueeze", &torchast::Unsqueeze);
  (void)m.def("TensorIndex", &torchast::TensorIndex);
  (void)m.def("ScatterUpdate", &torchast::ScatterUpdate);
  (void)m.def("VectorMax", &torchast::VectorMax);
  m.def("Expand", [](int64_t a, const int64_t& b, const std::vector<int>& c) {
    return torchast::Expand(a, b, c);
  });
  m.def("Expand", [](int64_t a, const int64_t& b, std::string str, const std::vector<int>& c) {
    return torchast::Expand(a, b, str, c);
  });
  (void)m.def("Assemble", &torchast::Assemble);
  (void)m.def("Sin", &torchast::Sin);
  (void)m.def("Cos", &torchast::Cos);
  (void)m.def("Softmax", &torchast::Softmax);
  (void)m.def("RmsNorm", &torchast::RmsNorm);
  (void)m.def("Concat", &torchast::Concat);
  (void)m.def("NewCompact", &torchast::NewCompact);
  (void)m.def("Pad", &torchast::Pad);
  (void)m.def("Assign", &torchast::Assign);
  (void)m.def("ArgSort", &torchast::ArgSort);
  (void)m.def("SoftmaxNew", &torchast::Softmax_new);
  (void)m.def("RmsNormNew", &torchast::RmsNorm_New);
  (void)m.def("RotateHalf", &torchast::RotateHalf);
  (void)m.def("Sigmoid", &torchast::Sigmoid);
  (void)m.def("ApplyRotaryPosEmb", &torchast::ApplyRotaryPosEmb);

  (void)m.def("A_Batch_MUL_B_3D", &torchast::Matrix::A_Batch_MUL_B_3D);
  (void)m.def("A_Batch_MUL_B_4D", &torchast::Matrix::A_Batch_MUL_B_4D);
  (void)m.def("A_Batch_MUL_B_T_3D", &torchast::Matrix::A_Batch_MUL_B_T_3D);
  (void)m.def("A_Batch_MUL_B_T_4D", &torchast::Matrix::A_Batch_MUL_B_T_4D);
  (void)m.def("A_Batch_MUL_B", &torchast::Matrix::A_Batch_MUL_B);
  (void)m.def("A_MUL_B", &torchast::Matrix::A_MUL_B);
  (void)m.def("A_MUL_Bt", &torchast::Matrix::A_MUL_Bt);
  (void)m.def("A_MUL_Bt_FA2", &torchast::Matrix::A_MUL_Bt_FA2);

  (void)m.def("AllGather", &torchast::Comm::AllGather);
//  (void)m.def("ReduceScatter", &torchast::Comm::ReduceScatter);
//  (void)m.def("AllReduce", &torchast::Comm::AllReduce);
//  (void)m.def("AllToAll", &torchast::Comm::AllToAll);
//  (void)m.def("Send", &torchast::Comm::Send);
//  (void)m.def("Recv", &torchast::Comm::Recv);

};
}  // namespace torchast
