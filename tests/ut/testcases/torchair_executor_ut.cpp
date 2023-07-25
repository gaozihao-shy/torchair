#define GTEST_HAS_DEATH_TEST 0
#include "executor.h"
#include "utils.h"
#include <gtest/gtest.h>


using namespace tng;
class CpuGraphExecutor : public Executor{
  Status Run(const std::vector<at::Tensor> &torch_inputs, const std::vector<c10::optional<at::Tensor>> &torch_outputs,
             std::vector<at::Tensor> &outputs, void *stream) override {
    return Status::Success();
  }
};

TEST(UTEST_Executor, RegisterExecutorCreator) {
  Executor::Creator creator;
  bool res = Executor::RegisterExecutorCreator(creator,0);
  EXPECT_EQ(res, true);
  // 异常场景
  res = Executor::RegisterExecutorCreator(creator,0);
  EXPECT_EQ(res, false);
}

TEST(UTEST_Executor, CreateInNpu) {
    GraphData graphData;
    std::vector<Placement> input_placements;
    input_placements.push_back(Placement::DEVICE);
    graphData.input_placements = input_placements;
    std::unique_ptr<Executor> executor = std::unique_ptr<Executor>(new CpuGraphExecutor());
    Status res = Executor::Create(std::make_shared<GraphData>(graphData),executor);
    std::cout<<res.IsSuccess()<<std::endl;
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}