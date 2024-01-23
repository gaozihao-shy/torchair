#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "softmax_no_workspace_tiling.h"
#define GET_TILING_DATA(tiling_data, tiling) \
    optiling::TilingData& tiling_data = *(optiling::TilingData*)(tiling);
#endif

#include "kernel_operator.h"
#include <math.h>
#include <iostream>
using namespace AscendC;

namespace utils {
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


extern "C" __global__ __aicore__ void softmax_no_workspace(GM_ADDR arg4_1, GM_ADDR buf3, GM_ADDR workspace, GM_ADDR tiling) {
//GET_TILING_DATA(t, tiling);
optiling::TilingData t;
int block_dim = GetBlockIdx();
//48, 4, 1, 16
t.s0 = 48;
t.s1 = 4;
t.s2 = 1;
t.s3 = 16;
  t.z0t_size = 4;
  t.z1t_size = 16;
t.z0Tb_size = 1;
//std::cout<<"block_dim == "<<block_dim<<"\n   tiling num == "<<t.z0t_size<<"  "<<t.z0Tb_size<<"   "<<t.s0<<"  "<<t.s1<<"  "<<t.s2<<std::endl;
const int z0TB = block_dim % ((t.s0 * t.s1 * t.s2) / (t.z0t_size * t.z0Tb_size)); block_dim /= (t.s0 * t.s1 * t.s2) / (t.z0t_size * t.z0Tb_size);

GlobalTensor<half> arg4_1_y;
arg4_1_y.SetGlobalBuffer((__gm__ half*)arg4_1);
GlobalTensor<half> store3_y;
store3_y.SetGlobalBuffer((__gm__ half*)buf3);

TPipe tpipe;
//std::cout<<"t.z0t_size == "<<t.z0t_size<<"  t.z1t_size == "<<t.z1t_size<<std::endl;
const uint32_t load_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t load_y_que_depth = 2;
const uint32_t load_y_que_buf_num = 2;
const uint32_t cast_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t max_y_size = (t.z0t_size - 1) + (t.z1t_size - 1) * 0 + 1;
const uint32_t load1_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t load1_y_que_depth = 2;
const uint32_t load1_y_que_buf_num = 2;
const uint32_t cast1_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t broadcast_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t sub_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t exp_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t sum_y_size = (t.z0t_size - 1) + (t.z1t_size - 1) * 0 + 1;
const uint32_t broadcast1_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t div_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t cast2_y_size = (t.z0t_size - 1) * t.s3 + (t.z1t_size - 1) + 1;
const uint32_t cast2_y_que_depth = 2;
const uint32_t cast2_y_que_buf_num = 2;


const uint32_t b0_size = utils::Max(cast_y_size * sizeof(float));
//std::cout<<"cast_y_size == "<<cast_y_size<<std::endl;
TBuf<TPosition::VECCALC> b0;
tpipe.InitBuffer(b0, utils::BlkAlign(b0_size));
LocalTensor<uint8_t> b0_buf = b0.Get<uint8_t>();

const uint32_t b1_size = utils::Max(max_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b1;
tpipe.InitBuffer(b1, utils::BlkAlign(b1_size));
LocalTensor<uint8_t> b1_buf = b1.Get<uint8_t>();

const uint32_t b2_size = utils::Max(cast1_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b2;
tpipe.InitBuffer(b2, utils::BlkAlign(b2_size));
LocalTensor<uint8_t> b2_buf = b2.Get<uint8_t>();

const uint32_t b3_size = utils::Max(broadcast_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b3;
tpipe.InitBuffer(b3, utils::BlkAlign(b3_size));
LocalTensor<uint8_t> b3_buf = b3.Get<uint8_t>();

const uint32_t b4_size = utils::Max(sub_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b4;
tpipe.InitBuffer(b4, utils::BlkAlign(b4_size));
LocalTensor<uint8_t> b4_buf = b4.Get<uint8_t>();

const uint32_t b5_size = utils::Max(exp_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b5;
tpipe.InitBuffer(b5, utils::BlkAlign(b5_size));
LocalTensor<uint8_t> b5_buf = b5.Get<uint8_t>();

const uint32_t b6_size = utils::Max(sum_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b6;
tpipe.InitBuffer(b6, utils::BlkAlign(b6_size));
LocalTensor<uint8_t> b6_buf = b6.Get<uint8_t>();

const uint32_t b7_size = utils::Max(broadcast1_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b7;
tpipe.InitBuffer(b7, utils::BlkAlign(b7_size));
LocalTensor<uint8_t> b7_buf = b7.Get<uint8_t>();

const uint32_t b8_size = utils::Max(div_y_size * sizeof(float));
TBuf<TPosition::VECOUT> b8;
tpipe.InitBuffer(b8, utils::BlkAlign(b8_size));
LocalTensor<uint8_t> b8_buf = b8.Get<uint8_t>();

const uint32_t q0_size = utils::Max(load_y_size * sizeof(half));
const uint32_t q0_depth = utils::Max(load_y_que_depth);
const uint32_t q0_buf_num = utils::Max(load_y_que_buf_num);
TQue<TPosition::VECIN, q0_depth> q0;
tpipe.InitBuffer(q0, q0_buf_num, utils::BlkAlign(q0_size));

const uint32_t q1_size = utils::Max(load1_y_size * sizeof(half));
const uint32_t q1_depth = utils::Max(load1_y_que_depth);
const uint32_t q1_buf_num = utils::Max(load1_y_que_buf_num);
TQue<TPosition::VECIN, q1_depth> q1;
tpipe.InitBuffer(q1, q1_buf_num, utils::BlkAlign(q1_size));

const uint32_t q2_size = utils::Max(cast2_y_size * sizeof(half));
const uint32_t q2_depth = utils::Max(cast2_y_que_depth);
const uint32_t q2_buf_num = utils::Max(cast2_y_que_buf_num);
TQue<TPosition::VECOUT, q2_depth> q2;
tpipe.InitBuffer(q2, q2_buf_num, utils::BlkAlign(q2_size));


TBuf<TPosition::VECCALC> tmp;
tpipe.InitBuffer(tmp, 8 * 1024);
LocalTensor<uint8_t> tmp_buf = tmp.Get<uint8_t>();
SetTmp(tmp_buf);
for (int z0Tb = 0; z0Tb < t.z0Tb_size; z0Tb++) {
for (int z1T = 0; z1T < t.s3 / t.z1t_size; z1T++) {
{
LocalTensor<uint8_t> q0_buf = q0.AllocTensor<uint8_t>();
LocalTensor<half> load_y;
load_y.SetAddrWithOffset(q0_buf, 0);
DataCopy(load_y[0], arg4_1_y[z0TB * (t.s3 * t.z0t_size * t.z0Tb_size) + z0Tb * (t.s3 * t.z0t_size) + z1T * t.z1t_size], DataCopyParams(t.z0t_size, utils::BlkLen<half>(t.z1t_size), utils::BlkLen<half>(t.s3 - t.z1t_size), 0));
q0.EnQue(q0_buf);
}
{
LocalTensor<uint8_t> q0_buf = q0.DeQue<uint8_t>();
LocalTensor<half> load_y;
load_y.SetAddrWithOffset(q0_buf, 0);
LocalTensor<float> cast_y;
cast_y.SetAddrWithOffset(b0_buf, 0);
Cast(cast_y[0], load_y[0], RoundMode::CAST_NONE, load_y_size);
pipe_barrier(PIPE_V);
LocalTensor<float> max_y;
max_y.SetAddrWithOffset(b1_buf, 0);
ReduceLast<float, WholeReduceMax, Max>(max_y[0], cast_y[0], t.z0t_size, t.z1t_size);
q0.FreeTensor(q0_buf);
}
{
LocalTensor<uint8_t> q1_buf = q1.AllocTensor<uint8_t>();
LocalTensor<half> load1_y;
load1_y.SetAddrWithOffset(q1_buf, 0);
DataCopy(load1_y[0], arg4_1_y[z0TB * (t.s3 * t.z0t_size * t.z0Tb_size) + z0Tb * (t.s3 * t.z0t_size) + z1T * t.z1t_size], DataCopyParams(t.z0t_size, utils::BlkLen<half>(t.z1t_size), utils::BlkLen<half>(t.s3 - t.z1t_size), 0));
q1.EnQue(q1_buf);
}
{
LocalTensor<uint8_t> q1_buf = q1.DeQue<uint8_t>();
LocalTensor<uint8_t> q2_buf = q2.AllocTensor<uint8_t>();
LocalTensor<half> load1_y;
load1_y.SetAddrWithOffset(q1_buf, 0);
LocalTensor<float> cast1_y;
cast1_y.SetAddrWithOffset(b2_buf, 0);
Cast(cast1_y[0], load1_y[0], RoundMode::CAST_NONE, load1_y_size);
LocalTensor<float> max_y;
max_y.SetAddrWithOffset(b1_buf, 0);
LocalTensor<float> broadcast_y;
broadcast_y.SetAddrWithOffset(b3_buf, 0);
BroadCastLastImpl(broadcast_y[0], max_y[0], BroadCastLastND{t.z0t_size, t.z1t_size, t.z0t_size, 1});
pipe_barrier(PIPE_V);
LocalTensor<float> sub_y;
sub_y.SetAddrWithOffset(b4_buf, 0);
Sub(sub_y[0], cast1_y[0], broadcast_y[0], cast1_y_size);
pipe_barrier(PIPE_V);
LocalTensor<float> exp_y;
exp_y.SetAddrWithOffset(b5_buf, 0);
Exp(exp_y[0], sub_y[0], sub_y_size);
pipe_barrier(PIPE_V);
LocalTensor<float> sum_y;
sum_y.SetAddrWithOffset(b6_buf, 0);
ReduceLast<float, WholeReduceSumAdapt, Add>(sum_y[0], exp_y[0], t.z0t_size, t.z1t_size);
pipe_barrier(PIPE_V);
LocalTensor<float> broadcast1_y;
broadcast1_y.SetAddrWithOffset(b7_buf, 0);
BroadCastLastImpl(broadcast1_y[0], sum_y[0], BroadCastLastND{t.z0t_size, t.z1t_size, t.z0t_size, 1});
pipe_barrier(PIPE_V);
LocalTensor<float> div_y;
div_y.SetAddrWithOffset(b8_buf, 0);
Div(div_y[0], exp_y[0], broadcast1_y[0], exp_y_size);
pipe_barrier(PIPE_V);
LocalTensor<half> cast2_y;
cast2_y.SetAddrWithOffset(q2_buf, 0);
Cast(cast2_y[0], div_y[0], RoundMode::CAST_NONE, div_y_size);
q2.EnQue(q2_buf);
q1.FreeTensor(q1_buf);
}
{
LocalTensor<uint8_t> q2_buf = q2.DeQue<uint8_t>();
LocalTensor<half> cast2_y;
cast2_y.SetAddrWithOffset(q2_buf, 0);
DataCopy(store3_y[z0TB * (t.s3 * t.z0t_size * t.z0Tb_size) + z0Tb * (t.s3 * t.z0t_size) + z1T * t.z1t_size], cast2_y[0], DataCopyParams(t.z0t_size, utils::BlkLen<half>(t.z1t_size), 0, utils::BlkLen<half>(t.s3 - t.z1t_size)));
q2.FreeTensor(q2_buf);
}
}
}
}
