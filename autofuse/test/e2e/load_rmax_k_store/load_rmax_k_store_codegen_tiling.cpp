#include "ascir.h"

#include <sstream>

extern "C" std::string CodegenTiling(const std::vector<ascir::ImplGraph> &impl_graphs) {
  std::stringstream ss;

  ss << "extern \"C\" void GetTiling(optiling::TilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_z0Tb_size(6);" << std::endl;
  ss << "  tiling_data.set_z0t_size(2);" << std::endl;
  ss << "  tiling_data.set_z1t_size(16);" << std::endl;
  ss << "}";

  return ss.str();
}

