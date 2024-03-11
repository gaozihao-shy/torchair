#ifndef TORCH_AIR_TORCH_AIR_CONCRETE_GRAPH_ERROR_CODE_H_
#define TORCH_AIR_TORCH_AIR_CONCRETE_GRAPH_ERROR_CODE_H_

#include <unistd.h>
#include <chrono>
#include <cstdarg>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace tng {
enum class SubModule {
  PTA = 0,
  OPS = 1,
  DIST = 2,
  GRAPH = 3,
  PROF = 4
};

enum class ErrCode {
  SUC = 0,
  PARAM = 1,
  TYPE = 2,
  VALUE = 3,
  PTR = 4,
  INTERNAL = 5,
  MEMORY = 6,
  NOT_SUPPORT = 7,
  NOT_FOUND = 8,
  UNAVAIL = 9,
  SYSCALL = 10,
  TIMEOUT = 11,
  PERMISSION = 12,
  ACL = 100,
  HCCL = 200,
  GE = 300
};

static std::string getCurrentTimestamp();
std::string formatErrorCode(SubModule submodule, ErrCode errorCode);
}  // namespace tng

#define PTA_ERROR(error) formatErrorCode(SubModule::PTA, error)
#define OPS_ERROR(error) formatErrorCode(SubModule::OPS, error)
#define DIST_ERROR(error) formatErrorCode(SubModule::DIST, error)
#define GRAPH_ERROR(error) formatErrorCode(SubModule::GRAPH, error)
#define PROF_ERROR(error) formatErrorCode(SubModule::PROF, error)

#endif  // TORCH_AIR_TORCH_AIR_CONCRETE_GRAPH_ERROR_CODE_H_
