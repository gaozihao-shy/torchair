#include <fstream>

#include "optimize.h"
#include "codegen.h"
#include "e2e_softmax.h"

int main() {
  ascir::HintGraph test_graph("e2e_softmax");
  Softmax_BeforeAutofuse(test_graph);

  std::vector<ascir::ImplGraph> impl_graphs;
  auto optimizer = optimize::Optimizer(optimize::OptimizerOptions{});
  optimizer.Optimize(test_graph, impl_graphs);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = "./libtest_e2e_softmax_codegen_tiling_gen.so", .tiling_lib_codegen_symbol = "CodegenTiling"});

  std::fstream kernel_file("e2e_softmax_kernel.cpp", std::ios::out);
  std::fstream tiling_file("e2e_softmax_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("e2e_softmax_tiling.h", std::ios::out);

  auto result = codegen.Generate(test_graph, impl_graphs);
  kernel_file << result.kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}
