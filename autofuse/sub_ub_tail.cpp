#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "load_sub_store_tiling.h"
#define GET_TILING_DATA(tiling_data, tiling) \
    optiling::TilingData& tiling_data = *(optiling::TilingData*)(tiling);
#endif

#include "kernel_operator.h"
#include <math.h>

using namespace AscendC;

namespace utils {
int Ceil(float num) {
int ceil_num = (int)num;
return num == (float)ceil_num ? ceil_num : (ceil_num + 1);
}

template <typename T>
constexpr inline __aicore__ T Min(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Min(const T a, const Ts... ts) {
  return a > Min(ts...) ? Min(ts...) : a;
}

template <typename T>
constexpr inline __aicore__ T Max(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Max(const T a, const Ts... ts) {
  return a > Max(ts...) ? a : Max(ts...);
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Sum(const T a, const Ts... ts) {
  return (a + ... + ts);
}

template<typename DataType>
constexpr inline __ai_core__ uint16_t BlkLen(uint32_t size) {
  return size / (ONE_BLK_SIZE / sizeof(DataType));
}

constexpr inline __ai_core__ uint16_t BlkAlign(uint32_t size) {
  return (size + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
}
}

/* AscendC Api Extend */
LocalTensor<uint8_t> g_local_tmp;
void SetTmp(LocalTensor<uint8_t> tmp){
    g_local_tmp = tmp;
};

template <typename T>
LocalTensor<T> GetTmp() {
    LocalTensor<T> tmp;
    tmp.SetAddrWithOffset(g_local_tmp, 0);
    return tmp;
}

template<typename T>
void WholeReduceSumAdapt(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal, const int32_t mask,
                         const int32_t repeatTimes, const int32_t dstRepStride, const int32_t srcBlkStride,
                         const int32_t srcRepStride, ReduceOrder order){
    WholeReduceSum(dstLocal, srcLocal, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride);
}

template <typename T,
          void (*WholeReduceFunc)(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal, const int32_t mask,
                                  const int32_t repeatTimes, const int32_t dstRepStride, const int32_t srcBlkStride,
                                  const int32_t srcRepStride, ReduceOrder order),
          void (*BinaryFunc)(const LocalTensor<T> &dstLocal, const LocalTensor<T> &src0Local,
                             const LocalTensor<T> &src1Local, const int32_t &calCount)>
void ReduceLast(const LocalTensor<T> &dst, const LocalTensor<T> &src, const int32_t m, const int32_t k) {
    if (k <= FULL_MASK_LEN && (k * sizeof(half) % ONE_BLK_SIZE == 0)) {
      int32_t srcRepStride = (k * sizeof(T) + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE;
      WholeReduceFunc(dst, src, k, m, 1, 1, srcRepStride, ReduceOrder::ORDER_ONLY_VALUE);
    } else if (k > FULL_MASK_LEN && k % FULL_MASK_LEN == 0 && m < FULL_MASK_LEN) {
      WholeReduceFunc(dst, src, FULL_MASK_LEN, m, 1, 1, utils::BlkLen<T>(k), ReduceOrder::ORDER_ONLY_VALUE);

      auto tmp_buf = GetTmp<T>();
      for (int i = FULL_MASK_LEN; i < k; i += FULL_MASK_LEN) {
        pipe_barrier(PIPE_V);
        WholeReduceFunc(tmp_buf, src[i], FULL_MASK_LEN, m, 1, 1, utils::BlkLen<T>(k), ReduceOrder::ORDER_ONLY_VALUE);
        pipe_barrier(PIPE_V);
        BinaryFunc(dst, dst, tmp_buf, m);
      }
    } else {
      ASSERT(false && "Reduce k size not support.");
    }
}


extern "C" __global__ __aicore__ void load_sub_store(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
GET_TILING_DATA(t, tiling);

int block_dim = GetBlockIdx();
const int z0B = block_dim % (utils::Ceil(1.0 * t.s0 / t.z0b_size)); block_dim /= t.s0 / t.z0b_size;

const int z0b_loop_size = (z0B + 1 ) * t.z0b_size > t.s0 ? t.s0 - z0B * t.z0b_size : t.z0b_size;

GlobalTensor<half> x1_y;
x1_y.SetGlobalBuffer((__gm__ half*)x1);
GlobalTensor<half> x2_y;
x2_y.SetGlobalBuffer((__gm__ half*)x2);
GlobalTensor<half> store_y;
store_y.SetGlobalBuffer((__gm__ half*)y);

TPipe tpipe;

const uint32_t load1_y_size = (t.z1t_size - 1) * t.s2 + (t.s2 - 1) + 1;
const uint32_t load1_y_que_depth = 2;
const uint32_t load1_y_que_buf_num = 2;
const uint32_t load2_y_size = (t.z1t_size - 1) * t.s2 + (t.s2 - 1) + 1;
const uint32_t load2_y_que_depth = 2;
const uint32_t load2_y_que_buf_num = 2;
const uint32_t sub_y_size = (t.z1t_size - 1) * t.s2 + (t.s2 - 1) + 1;
const uint32_t sub_y_que_depth = 2;
const uint32_t sub_y_que_buf_num = 2;


const uint32_t q0_size = utils::Max(load1_y_size * sizeof(half));
const uint32_t q0_depth = utils::Max(load1_y_que_depth);
const uint32_t q0_buf_num = utils::Max(load1_y_que_buf_num);
TQue<TPosition::VECIN, q0_depth> q0;
tpipe.InitBuffer(q0, q0_buf_num, utils::BlkAlign(q0_size));

const uint32_t q1_size = utils::Max(load2_y_size * sizeof(half));
const uint32_t q1_depth = utils::Max(load2_y_que_depth);
const uint32_t q1_buf_num = utils::Max(load2_y_que_buf_num);
TQue<TPosition::VECIN, q1_depth> q1;
tpipe.InitBuffer(q1, q1_buf_num, utils::BlkAlign(q1_size));

const uint32_t q2_size = utils::Max(sub_y_size * sizeof(half));
const uint32_t q2_depth = utils::Max(sub_y_que_depth);
const uint32_t q2_buf_num = utils::Max(sub_y_que_buf_num);
TQue<TPosition::VECOUT, q2_depth> q2;
tpipe.InitBuffer(q2, q2_buf_num, utils::BlkAlign(q2_size));


TBuf<TPosition::VECCALC> tmp;
tpipe.InitBuffer(tmp, 8 * 1024);
LocalTensor<uint8_t> tmp_buf = tmp.Get<uint8_t>();
SetTmp(tmp_buf);
for (int z0b = 0; z0b < z0b_loop_size; z0b++) {
for (int z1T = 0; z1T < utils::Ceil(1.0 * t.s1 / t.z1t_size); z1T++) {
{
LocalTensor<uint8_t> q0_buf = q0.AllocTensor<uint8_t>();
LocalTensor<uint8_t> q1_buf = q1.AllocTensor<uint8_t>();
LocalTensor<half> load1_y;
load1_y.SetAddrWithOffset(q0_buf, 0);
DataCopyPad(load1_y[0], x1_y[z0B * (t.s1 * t.s2 * t.z0b_size) + z0b * (t.s1 * t.s2) + z1T * (t.s2 * t.z1t_size)], DataCopyParams(1, (uint16_t)(utils::Min(load1_y_size, load1_y_size * t.s1 / t.z1t_size - z1T * load1_y_size) * sizeof(half)), 0, 0), DataCopyPadParams());
LocalTensor<half> load2_y;
load2_y.SetAddrWithOffset(q1_buf, 0);
DataCopyPad(load2_y[0], x2_y[z0B * (t.s1 * t.s2 * t.z0b_size) + z0b * (t.s1 * t.s2) + z1T * (t.s2 * t.z1t_size)], DataCopyParams(1, (uint16_t)(utils::Min(load2_y_size, load2_y_size * t.s1 / t.z1t_size - z1T * load2_y_size) * sizeof(half)), 0, 0), DataCopyPadParams());
q0.EnQue(q0_buf);
q1.EnQue(q1_buf);
}
{
LocalTensor<uint8_t> q0_buf = q0.DeQue<uint8_t>();
LocalTensor<uint8_t> q1_buf = q1.DeQue<uint8_t>();
LocalTensor<uint8_t> q2_buf = q2.AllocTensor<uint8_t>();
LocalTensor<half> load1_y;
load1_y.SetAddrWithOffset(q0_buf, 0);
LocalTensor<half> load2_y;
load2_y.SetAddrWithOffset(q1_buf, 0);
LocalTensor<half> sub_y;
sub_y.SetAddrWithOffset(q2_buf, 0);
Sub(sub_y[0], load1_y[0], load2_y[0], utils::Min(load1_y_size, load1_y_size * t.s1 / t.z1t_size - z1T * load1_y_size));
q2.EnQue(q2_buf);
q0.FreeTensor(q0_buf);
q1.FreeTensor(q1_buf);
}
{
LocalTensor<uint8_t> q2_buf = q2.DeQue<uint8_t>();
LocalTensor<half> sub_y;
sub_y.SetAddrWithOffset(q2_buf, 0);
DataCopyPad(store_y[z0B * (t.s1 * t.s2 * t.z0b_size) + z0b * (t.s1 * t.s2) + z1T * (t.s2 * t.z1t_size)], sub_y[0], DataCopyParams(1, (uint16_t)(utils::Min(sub_y_size, sub_y_size * t.s1 / t.z1t_size - z1T * sub_y_size) * sizeof(half)), 0, 0));
q2.FreeTensor(q2_buf);
}
}
}
}
