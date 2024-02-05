#include <gtest/gtest.h>
#include "tikicpulib.h"
#include <math.h>
#include "softmax_no_workspace_tiling.h"
extern "C" __global__ __aicore__ void softmax_no_workspace(GM_ADDR size_vars, GM_ADDR arg4_1, GM_ADDR buf3, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void load_abs_store(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" void GetTiling(optiling::TilingData& tiling_data);
#define e 2.718281828459
class E2E_Softmax_No_Workspace_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {
};

TEST_P(E2E_Softmax_No_Workspace_Code, CalculateCorrect_Softmax) {
  auto test_shape = GetParam();

  uint32_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1] * test_shape[2] * test_shape[3];

  optiling::TilingData tiling_data;
  half *x = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *y = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *expect = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);

  // Prepare test and expect data
  int a = 1;
  for (int i1 = 0; i1 < test_shape[0]; i1++) {
    for (int i2 = 0; i2 < test_shape[1]; i2++) {
      for (int i3 = 0; i3 < test_shape[2]; i3++) {
        a = 1;
        for (int i4 = 0; i4 < test_shape[3]; i4++) {
          x[i1][i2][i3][i4] = a++;
        }
      }
    }
  }

  double result = 0.0;
  for (int i1 = 0; i1 < test_shape[0]; i1++) {
    for (int i2 = 0; i2 < test_shape[1]; i2++) {
      for (int i3 = 0; i3 < test_shape[2]; i3++) {
        result = 0.0;
        for (int i4 = 0; i4 < test_shape[3]; i4++) {
          result += pow(e, x[i1][i2][i3][i4] - 16);
        }
        for (int i4 = 0; i4 < test_shape[3]; i4++) {
          expect[i1][i2][i3][i4] = pow(e, [i1][i2][i3][i4]) / result;
        }
      }
    }
  }

  // Launch
  tiling_data.block_dim = block_dim;
  tiling_data.s0 = test_shape[0];
  tiling_data.s1 = test_shape[1];
  tiling_data.s2 = test_shape[2];
  tiling_data.s3 = test_shape[3];
  GetTiling(tiling_data);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(softmax_no_workspace, tiling_data.block_dim, (uint8_t *)x,
              nullptr, (uint8_t *)y, nullptr, (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    half diff = y[i] - expect[i];
    if (diff > (half)0.0001 || diff < (half)-0.0001) {
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_Softmax_No_Workspace_Code,
    ::testing::Values(std::vector<int>{48, 4, 1, 16}));
