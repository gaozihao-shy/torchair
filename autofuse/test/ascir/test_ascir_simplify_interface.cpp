/**
* Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/
#include <gtest/gtest.h>
#include "ascir_ops.h"
#include "cg_utils.h"

namespace ascir {
namespace cg {

void graph_parse2(ascir::Graph &graph) {
  auto b = graph.axis[0].id;
  auto n = graph.axis[1].id;
  auto g = graph.axis[2].id;
  auto s1 = graph.axis[3].id;
  auto s2 = graph.axis[4].id;
  auto d = graph.axis[5].id;

  auto [s1T, s1t] = graph.TileSplit(s1);
  auto mcAxis = graph.MergeAxis({b, n, g, s1T.id});
  auto [mcAxisB, mcAxisb] = graph.BlockSplit(mcAxis.id);

  auto [s2T, s2t] = graph.TileSplit(s2);
  graph.UpdateAxisAlign(s2t.id, 64);

  auto [s1tT, s1tt] = graph.TileSplit(s1t.id);
  graph.UpdateAxisAlign(s1tt.id, 8);
  graph.UpdateAxisAllowUnalignedTail(s1tt.id, false);

  std::vector<AxisId> bmm1VectorizedAxis{s1t.id, s2t.id, d};
  std::vector<AxisId> vec1VectorizedAxis{s1tt.id, s2t.id, d};
  std::vector<AxisId> bmm2VectorizedAxis{s1t.id, d, s2t.id};

  auto [mm1s1tT, mm1s1tt] = graph.TileSplit(s1t.id, "mm1s1tt", "mm1s1tT");
  auto [mm1s2tT, mm1s2tt] = graph.TileSplit(s2t.id, "mm1s2tt", "mm1s2tT");
  graph.UpdateAxisAllowUnalignedTail(mm1s1tt.id, false);
  graph.UpdateAxisAllowUnalignedTail(mm1s2tt.id, false);
  graph.UpdateAxisAlign(mm1s1tt.id, 16);
  graph.UpdateAxisAlign(mm1s2tt.id, 16);

  auto common_axis_oper = [&] (NodeView &node) {
    graph.ApplySplit(node, s1T.id, s1t.id, s1);
    graph.ApplyMerge(node, mcAxis.id);
    graph.ApplySplit(node, mcAxisB.id, mcAxisb.id, mcAxis.id);
    graph.ApplySplit(node, s2T.id, s2t.id, s2);
    graph.ApplySplit(node, mm1s1tT.id, mm1s1tt.id, s1t.id);
    graph.ApplySplit(node, mm1s2tT.id, mm1s2tt.id, s2t.id);
    node.attr.sched.loop_axis = mm1s2tT.id;
  };

  auto query = graph.Find("query");
  common_axis_oper(query);
  graph.ApplyReorder(query, {mcAxisB.id, mcAxisb.id, s2T.id, mm1s1tT.id, mm1s2tT.id, mm1s1tt.id, mm1s2tt.id, d});
  query.outputs[0].vectorized_axis = {mm1s1tT.id, mm1s2tT.id, mm1s1tt.id, mm1s2tt.id, d};

  auto key = graph.Find("key");
  common_axis_oper(key);
  graph.ApplyReorder(key, {mcAxisB.id, mcAxisb.id, s2T.id, mm1s1tT.id, mm1s2tT.id, mm1s1tt.id, d, mm1s2tt.id});
  key.outputs[0].vectorized_axis = {mm1s1tT.id, mm1s2tT.id, mm1s1tt.id, d, mm1s2tt.id};

  auto bmm1 = graph.Find("bmm1");
  common_axis_oper(bmm1);
  graph.ApplyReorder(bmm1, {mcAxisB.id, mcAxisb.id, s2T.id, mm1s1tT.id, mm1s2tT.id, mm1s1tt.id, mm1s2tt.id, d});
  bmm1.outputs[0].vectorized_axis = {mm1s1tT.id, mm1s2tT.id, mm1s1tt.id, mm1s2tt.id, d};

  auto common_axis_oper_2 = [&] (NodeView &node) {
    graph.ApplySplit(node, s1T.id, s1t.id, s1);
    graph.ApplyMerge(node, mcAxis.id);
    graph.ApplySplit(node, mcAxisB.id, mcAxisb.id, mcAxis.id);
    graph.ApplySplit(node, s2T.id, s2t.id, s2);
    graph.ApplySplit(node, s1tT.id, s1tt.id, s1t.id);
    graph.ApplyReorder(node, {mcAxisB.id, mcAxisb.id, s2T.id, s1tT.id, s1tt.id, s2t.id, d});
    node.attr.sched.loop_axis = s1tT.id;
  };

  std::vector<std::string> NodesAixsConfig = {
      "load1", "loadPse", "castPse", "add1", "mul1", "loadAttenMask", "select", "loadDropMask",
      "dropout", "castVec1Res", "softmaxApiTmpBuf"
  };

  AXIS_OPER_LOOP(NodesAixsConfig) {
    auto &node_name = *iter;
    auto node = graph.Find(node_name.c_str());
    common_axis_oper_2(node);
    node.outputs[0].vectorized_axis = vec1VectorizedAxis;
  }

  auto flashSoftmax_node = graph.Find("flashSoftmax");
  common_axis_oper_2(flashSoftmax_node);
  flashSoftmax_node.outputs[0].vectorized_axis = vec1VectorizedAxis;
  flashSoftmax_node.outputs[1].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d};
  flashSoftmax_node.outputs[2].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d};

  std::vector<std::string> NodesAixsConfig2 = {
      "storeVec1Res", "softmaxExp", "storeSoftmaxMax"
  };
  AXIS_OPER_LOOP(NodesAixsConfig2) {
    auto &node_name = *iter;
    auto node = graph.Find(node_name.c_str());
    common_axis_oper_2(node);
    node.outputs[0].vectorized_axis = {s1tT.id, s1tt.id, s2t.id, d};
  }

  auto [mm2s1tT, mm2s1tt] = graph.TileSplit(s1t.id, "mm2s1tt", "mm2s1tT");
  auto [dT, dt] = graph.TileSplit(d, "dt", "dT");
  graph.UpdateAxisAllowUnalignedTail(mm2s1tt.id, false);
  graph.UpdateAxisAlign(dt.id, 16);
  graph.UpdateAxisAlign(mm2s1tt.id, 16);

  auto common_axis_oper_3 = [&] (NodeView &node) {
    graph.ApplySplit(node, s1T.id, s1t.id, s1);
    graph.ApplyMerge(node, mcAxis.id);
    graph.ApplySplit(node, mcAxisB.id, mcAxisb.id, mcAxis.id);
    graph.ApplySplit(node, s2T.id, s2t.id, s2);
    graph.ApplySplit(node, mm2s1tT.id, mm2s1tt.id, s1t.id);
    graph.ApplySplit(node, dT.id, dt.id, d);
    graph.ApplyReorder(node, {mcAxisB.id, mcAxisb.id, s2T.id, mm2s1tT.id, dT.id, mm2s1tt.id, s2t.id, dt.id});
    node.attr.sched.loop_axis = dT.id;
    node.outputs[0].vectorized_axis = {mm2s1tT.id, dT.id, mm2s1tt.id, s2t.id, dt.id};
  };

  std::vector<std::string> NodesAixsConfig3 = {
      "value", "bmm2"
  };
  AXIS_OPER_LOOP(NodesAixsConfig3) {
    auto &node_name = *iter;
    auto node = graph.Find(node_name.c_str());
    common_axis_oper_3(node);
  }

  auto [s1Vec2tT, s1Vec2tt] = graph.TileSplit(s1t.id, "s1tt2", "s1tT2");
  std::vector<AxisId> vec2VectorizedAxis{s1Vec2tt.id, s2t.id};

  auto common_axis_oper_4 = [&] (NodeView &node) {
    graph.ApplySplit(node, s1T.id, s1t.id, s1);
    graph.ApplyMerge(node, mcAxis.id);
    graph.ApplySplit(node, mcAxisB.id, mcAxisb.id, mcAxis.id);
    graph.ApplySplit(node, s2T.id, s2t.id, s2);
    graph.ApplySplit(node, s1Vec2tT.id, s1Vec2tt.id, s1t.id);
    graph.ApplyReorder(node, {mcAxisB.id, mcAxisb.id, s2T.id, s1Vec2tT.id, s1Vec2tt.id, s2t.id, d});
    node.attr.sched.loop_axis = s1Vec2tT.id;
    node.outputs[0].vectorized_axis = vec2VectorizedAxis;
  };
  std::vector<std::string> NodesAixsConfig4 = {
      "load2", "addResOut", "loadAddResOut", "mulRes", "addRes", "div", "castBmm2Res", "store"
  };
  AXIS_OPER_LOOP(NodesAixsConfig4) {
    auto &node_name = *iter;
    auto node = graph.Find(node_name.c_str());
    common_axis_oper_4(node);
  }
}

void graph_parse3(ascir::Graph &graph) {
  int tensorID = 0;
  int queID = 0;
  int bufID = 0;
  int mmRes1Que = queID++;
  int stage1Que = queID++;
  int pseTBuf = bufID++;
  int commonTbuf = bufID++;
  int maskTbufPing = bufID++;
  int maskTbufPong = bufID++;
  int softmaxMaxBuf = bufID++;
  int softmaxSumQueue = queID++;
  int softmaxExpQueue = queID++;
  int stage2Buf = bufID++;
  int stage1ResQueue = queID++;
  int mm2ResQueue = queID++;
  int vec2ResQueue = queID++;

  AscIRAllocMemUtils ascir_allocmem(graph);
  auto bmm1_node = graph.Find("bmm1");
  ascir_allocmem.SetOutputsMemAttrWithQueue(bmm1_node, MEM_HARDWARE_GM, POSITION_GM, mmRes1Que);

  auto load1_node = graph.Find("load1");
  ascir_allocmem.SetOutputsMemAttrWithQueue(load1_node, MEM_HARDWARE_UB, POSITION_VECIN, stage1Que);

  auto loadPse_node = graph.Find("loadPse");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(loadPse_node, MEM_HARDWARE_UB, POSITION_VECIN, commonTbuf);

  auto castPse_node = graph.Find("castPse");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(castPse_node, MEM_HARDWARE_UB, POSITION_VECOUT, pseTBuf);

  auto add1_node = graph.Find("add1");
  ascir_allocmem.SetOutputsMemAttrWithQueue(add1_node, MEM_HARDWARE_UB, POSITION_VECOUT, stage1Que);

  auto select_node = graph.Find("select");
  ascir_allocmem.SetOutputsMemAttrWithQueue(select_node, MEM_HARDWARE_UB, POSITION_VECOUT, stage1Que);

  auto softmaxExp_node = graph.Find("softmaxExp");
  ascir_allocmem.SetOutputsMemAttrWithQueue(softmaxExp_node, MEM_HARDWARE_UB, POSITION_VECIN, softmaxExpQueue);

  auto softmaxApiTmpBuf_node = graph.Find("softmaxApiTmpBuf");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(softmaxApiTmpBuf_node, MEM_HARDWARE_UB, POSITION_VECIN, commonTbuf);

  auto flashSoftmax_node = graph.Find("flashSoftmax");
  ascir_allocmem.SetOutputsMemAttrWithQueue(flashSoftmax_node, MEM_HARDWARE_UB, POSITION_VECOUT, stage1Que, 2, 2, 0);
  ascir_allocmem.SetOutputsMemAttrWithBuffer(flashSoftmax_node, MEM_HARDWARE_UB, POSITION_VECOUT, softmaxMaxBuf, 1);
  ascir_allocmem.SetOutputsMemAttrWithQueue(flashSoftmax_node, MEM_HARDWARE_UB, POSITION_VECOUT, softmaxSumQueue, 2, 2, 2);

  auto loadAttenMask_node = graph.Find("loadAttenMask");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(loadAttenMask_node, MEM_HARDWARE_UB, POSITION_VECIN, maskTbufPing);

  auto loadDropMask_node = graph.Find("loadDropMask");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(loadDropMask_node, MEM_HARDWARE_UB, POSITION_VECIN, maskTbufPong);

  auto dropout_node = graph.Find("dropout");
  ascir_allocmem.SetOutputsMemAttrWithQueue(dropout_node, MEM_HARDWARE_UB, POSITION_VECOUT, stage1Que, 2, 2);

  auto castVec1Res_node = graph.Find("castVec1Res");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(castVec1Res_node, MEM_HARDWARE_UB, POSITION_VECOUT, pseTBuf);

  auto storeVec1Res_node = graph.Find("storeVec1Res");
  ascir_allocmem.SetOutputsMemAttrWithQueue(storeVec1Res_node, MEM_HARDWARE_GM, POSITION_GM, stage1ResQueue, 2, 2);

  auto bmm2_node = graph.Find("bmm2");
  ascir_allocmem.SetOutputsMemAttrWithQueue(bmm2_node, MEM_HARDWARE_GM, POSITION_GM, mm2ResQueue, 2, 2);

  auto load2_node = graph.Find("load2");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(load2_node, MEM_HARDWARE_UB, POSITION_VECIN, commonTbuf);

  auto addResOut_node = graph.Find("addResOut");
  ascir_allocmem.SetOutputsMemAttrWithQueue(addResOut_node, MEM_HARDWARE_GM, POSITION_GM, vec2ResQueue, 2, 2);

  auto loadAddResOut_node = graph.Find("loadAddResOut");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(loadAddResOut_node, MEM_HARDWARE_UB, POSITION_VECIN, stage2Buf);

  auto mulRes_node = graph.Find("mulRes");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(mulRes_node, MEM_HARDWARE_UB, POSITION_VECOUT, stage2Buf);

  auto addRes_node = graph.Find("addRes");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(addRes_node, MEM_HARDWARE_UB, POSITION_VECOUT, stage2Buf);

  auto castBmm2Res_node = graph.Find("castBmm2Res");
  ascir_allocmem.SetOutputsMemAttrWithBuffer(castBmm2Res_node, MEM_HARDWARE_UB, POSITION_VECOUT, stage2Buf);

  auto store_node = graph.Find("store");
  ascir_allocmem.SetOutputsMemAttrWithGlobal(store_node, MEM_HARDWARE_GM, POSITION_GM, 0, 0);

  auto storeSoftmaxMax_node = graph.Find("storeSoftmaxMax");
  ascir_allocmem.SetOutputsMemAttrWithGlobal(storeSoftmaxMax_node, MEM_HARDWARE_GM, POSITION_GM, 0, 0);
}

TEST(SimplifyInterface, TestSparseWiths1s2d) {
  ascir::Graph graph("test");
  auto ONE = SizeExpr::One();
  auto ZERO = SizeExpr::Zero();

  auto B = graph.CreateSizeVar("B");
  auto N = graph.CreateSizeVar("N");
  auto G = graph.CreateSizeVar("G");
  auto S1 = graph.CreateSizeVar("S1");
  auto S2 = graph.CreateSizeVar("S2");
  auto D = graph.CreateSizeVar("D");
  auto BL = graph.CreateSizeVar("BL", 4);

  auto b = graph.CreateAxis("b", B);
  auto n = graph.CreateAxis("n", N);
  auto g = graph.CreateAxis("g", G);
  auto s1 = graph.CreateAxis("s1", S1);
  auto s2 = graph.CreateAxis("s2", S2);
  auto d = graph.CreateAxis("d", D);

  auto preToken = graph.CreateSizeVar("PreToken");
  auto nextToken = graph.CreateSizeVar("nextToken");

  Sparse::AxisInfo pre_axis;
  pre_axis.id = s1.id;
  pre_axis.position = preToken;

  Sparse::AxisInfo next_axis;
  next_axis.id = s2.id;
  next_axis.position = nextToken;

  graph.CreateObliqueBandSparse(pre_axis, next_axis);

  auto bmm1ResAxis = {b.id, n.id, g.id, s1.id, s2.id, d.id};
  auto bmm2ResAxis = {b.id, n.id, g.id, s1.id, s2.id, d.id};

  OPTION_LOOP(cg::Axes({b, n, g, s1, s2, d}), cg::LoopOption{true}) {
    auto query = cg::ContiguousData("query", graph, ge::DT_FLOAT16, {b, n, g, s1, d});
    auto key = cg::ContiguousData("key", graph, ge::DT_FLOAT16, {b, n, g, s2, d});
    auto bmm1 = cg::MatMul("bmm1", query.y, key.y);
    bmm1.y.dtype = ge::DT_FLOAT;
    bmm1.y.SetContiguousView({b, n, g, s1, s2});
    cg::PadOutputViewToSched(bmm1.y);

    auto load1 = cg::Load("load1", bmm1.y);
    auto pse = cg::ContiguousData("pse", graph, ge::DT_FLOAT16, {b, n, g, s1, s2});
    auto loadPse = cg::Load("loadPse", pse.y);
    auto castPse = cg::Cast("castPse", loadPse.y, ge::DT_FLOAT);
    auto add1 = cg::Add("add1", load1.y, castPse.y);
    auto scaleValue = cg::ContiguousData("scaleValue", graph, ge::DT_FLOAT, {});
    auto mul1 = cg::Muls("mul1", add1.y, scaleValue.y);
    auto attenMask = cg::ContiguousData("attenMask", graph, ge::DT_UINT8, {b, s1, s2});
    auto loadAttenMask = cg::Load("loadAttenMask", attenMask.y);

    auto select = cg::Select("select", mul1.y, loadAttenMask.y);
    select.y.axis = bmm1ResAxis;
    select.y.repeats = {B, N, G, S1, S2, ONE};
    select.y.strides = {N*G*S1*S2, G*S1*S2, S1*S2, S2, ONE, ZERO};

    auto softmaxExp = cg::TbufData("softmaxExp", graph, ge::DT_FLOAT, bmm1ResAxis, {ONE, ONE, ONE, S1, ONE, ONE}, {ZERO, ZERO, ZERO, BL, ZERO, ZERO});
    auto softmaxApiTmpBuf = cg::ContiguousTbufData("softmaxApiTmpBuf", graph, ge::DT_FLOAT, {s1, s2});
    auto flashSoftmax = cg::FlashSoftmax("flashSoftmax", select.y, softmaxExp.y, softmaxApiTmpBuf.y);
    flashSoftmax.y1.SetContiguousView({b, n, g, s1, s2});
    cg::PadOutputViewToSched(flashSoftmax.y1);
    flashSoftmax.y2.axis = bmm1ResAxis;
    flashSoftmax.y2.repeats = {B, N, G, S1, S2, ONE};
    flashSoftmax.y2.strides = {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO};
    flashSoftmax.y3.axis = bmm1ResAxis;
    flashSoftmax.y3.repeats = {B, N, G, S1, S2, ONE};
    flashSoftmax.y3.strides = {N*G*S1*BL, G*S1*BL, S1*BL, BL, ZERO, ZERO};

    auto storeSoftmaxMax = cg::Store("storeSoftmaxMax", flashSoftmax.y3);
    auto softmaxMax = cg::Output("softmaxMax", storeSoftmaxMax.y);
    auto dropMask = cg::ContiguousData("dropMask", graph, ge::DT_UINT8, {b, n, g, s1, s2});
    auto loadDropMask = cg::Load("loadDropMask", dropMask.y);

    auto dropout = cg::Dropout("dropout", flashSoftmax.y1, loadDropMask.y);
    dropout.y.SetContiguousView({b, n, g, s1, s2});
    cg::PadOutputViewToSched(dropout.y);

    auto castVec1Res = cg::Cast("castVec1Res", dropout.y, ge::DT_FLOAT16);
    auto storeVec1Res = cg::Store("storeVec1Res", castVec1Res.y);
    auto value = cg::ContiguousData("value", graph, ge::DT_FLOAT16, {b, n, g, s2, d});
    auto bmm2 = cg::MatMul("bmm2", storeVec1Res.y, value.y);
    bmm2.y.dtype = ge::DT_FLOAT;
    bmm2.y.SetContiguousView({b, n, g, s1, d});
    cg::PadOutputViewToSched(bmm2.y);

    auto load2 = cg::Load("load2", bmm2.y);
    auto addResOut = cg::ContiguousData("addResOut", graph, ge::DT_FLOAT, {b, n, g, s1, d});
    auto loadAddResOut = cg::Load("loadAddResOut", addResOut.y);
    auto mulRes = cg::Mul("mulRes", loadAddResOut.y, softmaxExp.y);
    auto addRes = cg::Add("addRes", load2.y, mulRes.y);
    auto div = cg::Div("div", addRes.y, flashSoftmax.y3);
    auto castBmm2Res = cg::Cast("castBmm2Res", div.y, ge::DT_FLOAT16);
    auto store = cg::Store("store", castBmm2Res.y);

    auto buf = cg::Output("buf", store.y);
    buf.y.dtype = ge::DT_FLOAT16;
    buf.y.SetContiguousView({b, n, g, s1, d});
    cg::PadOutputViewToSched(buf.y);

    graph.SetOutputs({buf, softmaxMax});
  }

  // api info
  std::unordered_map<std::string, NodeApi> NodeRegApi = {
      {"query", {API_TYPE_BUFFER, UNIT_NONE}},
      {"key", {API_TYPE_BUFFER, UNIT_NONE}},
      {"bmm1", {API_TYPE_COMPUTE, UNIT_CUBE}},
      {"load1", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"pse", {API_TYPE_BUFFER, UNIT_NONE}},
      {"loadPse", {API_TYPE_BUFFER, UNIT_MTE}},
      {"castPse", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"add1", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"scaleValue", {API_TYPE_BUFFER, UNIT_NONE}},
      {"mul1", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"attenMask", {API_TYPE_BUFFER, UNIT_NONE}},
      {"loadAttenMask", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"select", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"softmaxExp", {API_TYPE_BUFFER, UNIT_NONE}},
      {"flashSoftmax", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"storeSoftmaxMax", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"softmaxMax", {API_TYPE_BUFFER, UNIT_NONE}},
      {"dropMask", {API_TYPE_BUFFER, UNIT_NONE}},
      {"loadDropMask", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"dropout", {API_TYPE_BUFFER, UNIT_NONE}},
      {"castVec1Res", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"storeVec1Res", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"value", {API_TYPE_BUFFER, UNIT_NONE}},
      {"bmm2", {API_TYPE_COMPUTE, UNIT_CUBE}},
      {"load2", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"addResOut", {API_TYPE_BUFFER, UNIT_NONE}},
      {"loadAddResOut", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"mulRes", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"addRes", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"div", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"castBmm2Res", {API_TYPE_COMPUTE, UNIT_VECTOR}},
      {"store", {API_TYPE_COMPUTE, UNIT_MTE}},
      {"buf", {API_TYPE_BUFFER, UNIT_NONE}},
  };
  AscIRUtils::set_multi_api_types_and_utils(graph, NodeRegApi);

  graph_parse2(graph);
}

}
}