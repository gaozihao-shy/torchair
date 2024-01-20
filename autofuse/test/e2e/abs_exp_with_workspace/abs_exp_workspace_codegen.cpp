#include <fstream>

#include "ascir.h"
#include "ascir_utils.h"
#include "ascir_ops.h"
#include "optimize.h"
#include "codegen.h"

#include "e2e_abs_exp_with_workspace.h"

using namespace ascir;
using namespace ascir::ops;

int main(int argc, char *argv[]) {
  Graph graph("abs_exp_workspace");
  AbsExpWorkspace_BeforeAutofuse(graph);

  Graph impl_graph("LoadBroadcastStore_1");
  impl_graph.CopyFrom(graph);
  AbsExpWorkspace_AfterAutofuse(impl_graph);

  std::cout << ascir::utils::DebugImplGraphStr(impl_graph) << std::endl;

  std::string path = "/mnt/c/code/wxd/torchair/autofuse/build/test/e2e/abs_exp_with_workspace/libtest_abs_exp_workspace_tiling_gen.so";
  codegen::Codegen c(codegen::CodegenOptions{
      .tiling_lib_path = path,
      .tiling_lib_codegen_symbol = "CodegenTiling",
  });
  auto result = c.Generate(graph, {impl_graph});

  std::fstream kernel_file("abs_exp_workspace_kernel.cpp", std::ios::out);
  std::fstream tiling_file("abs_exp_workspace_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("abs_exp_workspace_tiling.h", std::ios::out);

  kernel_file << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;

  return 0;
}

