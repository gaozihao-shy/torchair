#include "logger.h"
#include <string>

namespace tng {
static std::string g_torchairDebugLogPath = "";
void SetDebugLogPath(const std::string& path) 
{
    g_torchairDebugLogPath = path;
}
const std::string& GetDebugLogPath() 
{
    return g_torchairDebugLogPath;
}
}