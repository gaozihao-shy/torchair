#include <fstream>
#include "optimize.h"
#include "codegen.h"
#include "e2e_softmax.h"
#include "ascir.h"

int main() {
  ascir::HintGraph graph("softmax_no_workspace");
  Softmax_BeforeAutofuse_no_workspace(graph);
  std::vector<ascir::ImplGraph> impl_graph;
  optimize::Optimizer optimizer{optimize::OptimizerOptions{}};
  optimizer.Optimize(graph, impl_graph);

  Softmax_AfterGetApiInfo_no_workspace(impl_graph[0]);

  std::string path = "/mnt/c/code/wxd/torchair/autofuse/cmake-build-debug/test/e2e/softmax_no_workspace/libtest_softmax_no_workspace_codegen_tiling_gen.so";
  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = path, .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("softmax_no_workspace_kernel.cpp", std::ios::out);
  std::fstream tiling_file("softmax_no_workspace_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("softmax_no_workspace_tiling.h", std::ios::out);

  auto result = codegen.Generate(graph, impl_graph);
  kernel_file << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}
