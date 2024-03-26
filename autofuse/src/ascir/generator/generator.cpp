/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "generator.h"
#include <sstream>
#include <algorithm>
#include <cstring>
#include <string>

#include "ascir_registry.h"
namespace ascir {
namespace {
const char *GetPureFileName(const char *path) {
  auto name = std::strrchr(path, '/');
  if (name == nullptr) {
    name = path;
  } else {
    ++name;
  }
  return name;
}

void GenAscIr(std::stringstream &ss_asc_ir) {
  for (const auto &type_and_def : AscirRegistry::GetInstance().GetAll()) {
    ss_asc_ir << "// Defined in file " << GetPureFileName(type_and_def.second.file_path.c_str()) << std::endl;
    ss_asc_ir << "REG_OPS(" << type_and_def.first << ")" << std::endl;

    // generate attr definitions
    const auto &attr_defs = type_and_def.second.attr_defs;
    if (!attr_defs.empty()) {
      ss_asc_ir << "  OPS_ATTR_NAME_START()" << std::endl;
      for (const auto &attr_def : attr_defs) {
        ss_asc_ir << "    OPS_ATTR_NAME(" << attr_def.name << ")" << std::endl;
      }
      ss_asc_ir << "  OPS_ATTR_NAME_END()" << std::endl;

      for (const auto &attr_def : attr_defs) {
        ss_asc_ir << "  OPS_ATTR(" << attr_def.name << ", " << attr_def.asc_ir_type << ")" << std::endl;
      }
    }

    // generate input output definitions
    const auto &input_defs = type_and_def.second.input_defs;
    for (size_t i = 0UL; i < input_defs.size(); ++i) {
      ss_asc_ir << "  OPS_INPUT(" << i << ", " << input_defs[i] << ")" << std::endl;
    }

    const auto &output_defs = type_and_def.second.output_defs;
    for (size_t i = 0UL; i < output_defs.size(); ++i) {
      ss_asc_ir << "  OPS_OUTPUT(" << i << ", " << output_defs[i] << ")" << std::endl;
    }

    ss_asc_ir << "END_OPS(" << type_and_def.first << ")" << std::endl << std::endl;
  }
}

void GenGeIr(std::stringstream &ss_ge_ir) {
  for (const auto &type_and_def : AscirRegistry::GetInstance().GetAll()) {
    ss_ge_ir << "REG_OP(" << type_and_def.first << ")" << std::endl;

    const auto &attr_defs = type_and_def.second.attr_defs;
    if (!attr_defs.empty()) {
      for (const auto &attr_def : attr_defs) {
        ss_ge_ir << "  .REQUIRED_ATTR(" << attr_def.name << ", " << attr_def.ge_ir_type << ")" << std::endl;
      }
    }

    const auto &input_defs = type_and_def.second.input_defs;
    for (const auto &input_def : input_defs) {
      ss_ge_ir << "  .INPUT(" << input_def << ", TensorType::ALL())" << std::endl;
    }

    const auto &output_defs = type_and_def.second.output_defs;
    for (const auto &output_def : output_defs) {
      ss_ge_ir << "  .OUTPUT(" << output_def << ", TensorType::ALL())" << std::endl;
    }

    ss_ge_ir << ".OP_END_FACTORY_REG(" << type_and_def.first << ")" << std::endl;
  }
}

void GetHeaderGuarderFromPath(const char *path, std::stringstream &ss) {
  auto name = GetPureFileName(path);

  ss << "ASCIR_OPS_";

  while (*name != '\0') {
    auto c = toupper(*name++);
    if (c < 'A' || c > 'Z') {
      ss << '_';
    } else {
      ss << (char)c;
    }
  }

  ss << '_';
}
}  // namespace

void GenAll(std::stringstream &ss) {
  std::stringstream ss_asc_ir, ss_ge_ir;
  GenAscIr(ss_asc_ir);
  GenGeIr(ss_ge_ir);

  ss << R"(#include "ascir_ops_utils.h")" << std::endl << std::endl;

  ss << "namespace ge {" << std::endl;
  ss << ss_ge_ir.str();
  ss << "}  // namespace ge" << std::endl << std::endl;

  ss << "namespace ascir {" << std::endl;
  ss << "namespace ops {" << std::endl;
  ss << ss_asc_ir.str();
  ss << "}  // namespace ops" << std::endl;
  ss << "}  // namespace ascir" << std::endl << std::endl;
}

void GenHeaderFileToStream(const char *path, std::stringstream &ss) {
  std::stringstream ss_header_guarder;
  GetHeaderGuarderFromPath(path, ss_header_guarder);
  auto guarder = ss_header_guarder.str();

  ss << "// Generated from asc-ir definition files, "
        "any modification made to this file may be overwritten after compile." << std::endl;
  ss << "// If you want to add self-defined asc-ir, please create a seperated header file." << std::endl;
  ss << "#ifndef " << guarder << std::endl;
  ss << "#define " << guarder << std::endl << std::endl;

  GenAll(ss);

  ss << "#endif  // " << guarder << std::endl;
}


void GenHeaderFile(const char *path) {
  std::stringstream ss;
  GenHeaderFileToStream(path, ss);
  // todo save to file
}

void PreventLinkerOptimizeForAscIrGenerator() {
  GenHeaderFile("::memory::");
}
}  // namespace ascir