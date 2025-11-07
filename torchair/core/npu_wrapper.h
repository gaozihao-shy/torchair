#ifndef NPU_WRAPPER_H_
#define NPU_WRAPPER_H_

#include <string>

namespace cpp_tng {
    void SetDebugLogPath(const std::string& path);
    const std::string& GetDebugLogPath();
}

#endif