#ifndef ASCIR_UTILS_HPP
#define ASCIR_UTILS_HPP

#include <string>
#include "ascir.h"

namespace ascir::utils {
/**
 * @brief Dumps the graph to a pbtxt file
 */
void DumpGraph(const ascir::Graph &graph, const std::string &dump_name);

/**
 * @brief Prints nodes info in graph.
 */
std::string DebugStr(ascir::Graph &graph);
};  // namespace ascir::utils

#endif
