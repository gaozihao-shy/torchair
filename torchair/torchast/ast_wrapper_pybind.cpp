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
      .def(py::init<>())                                       // 绑定构造函数
      .def("Add", &torchast::Context::Add)                     // 绑定 Add 方法
      .def("Get", &torchast::Context::Get)                     // 绑定 Get 方法
      .def("GetTensors", &torchast::Context::GetTensors)       // 绑定 GetTensors 方法
      .def("getAstHandle", &torchast::Context::getAstHandle)   // 绑定 getAstHandle 方法
      .def("setAstHandle", &torchast::Context::setAstHandle);  // 绑定 setAstHandle 方法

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
  (void)m.def("CreateTensor", &torchast::CreateTensor);
  (void)m.def("GetTensorDtype", &torchast::GetTensorDtype);
  (void)m.def("GetTensorDimNum", &torchast::GetTensorDimNum);
  (void)m.def("GetTensorDims", &torchast::GetTensorDims);

  // ast_api
  (void)m.def("Init", &torchast::Init, py::arg("SocVersion") = "");
  (void)m.def("BeginFunction", &torchast::BeginFunction);
  (void)m.def("EndFunction", &torchast::EndFunction);
  (void)m.def("AstSetCubeTileShapes", &torchast::AstSetCubeTileShapes);
  (void)m.def("AstSetVecTileShapes", &torchast::AstSetVecTileShapes);
  (void)m.def("Compile", &torchast::Compile);
  (void)m.def("GetWorkspaceSize", &torchast::GetWorkspaceSize);
  (void)m.def("Assign", &torchast::Assign);
  (void)m.def("Run", &torchast::Run);
  (void)m.def("AstFinalize", &torchast::AstFinalize);

  // ast_op
  py::class_<ascend::RoPETileShapeConfig>(m, "RoPETileShapeConfig")
      .def(py::init<>())  // 默认构造函数
      .def_readwrite("TwoDimsTileShape", &ascend::RoPETileShapeConfig::TwoDimsTileShape)
      .def_readwrite("ThreeDimsTileShape", &ascend::RoPETileShapeConfig::ThreeDimsTileShape)
      .def_readwrite("FourDimsTileShape", &ascend::RoPETileShapeConfig::FourDimsTileShape)
      .def_readwrite("FiveDimsTileShape", &ascend::RoPETileShapeConfig::FiveDimsTileShape);

  (void)m.def("Sub", &torchast::Sub);
  (void)m.def("Exp", &torchast::Exp);
  (void)m.def("View", &torchast::View);
  (void)m.def("AMatmulBt", &torchast::AMatmulBt);
  (void)m.def("RowMaxSingle", &torchast::RowMaxSingle);
  (void)m.def("Cast", &torchast::Cast);
  (void)m.def("RowSumSingle", &torchast::RowSumSingle);
  (void)m.def("AMatmulB", &torchast::AMatmulB);
  (void)m.def("Reciprocal", &torchast::Reciprocal);
  (void)m.def("Mul", &torchast::Mul);
  (void)m.def("VectorMax", &torchast::VectorMax);
  (void)m.def("Add", &torchast::Add);
  (void)m.def("Assemble", &torchast::Assemble);
  (void)m.def("AllGather", &torchast::AllGather);
};
}  // namespace torchast
