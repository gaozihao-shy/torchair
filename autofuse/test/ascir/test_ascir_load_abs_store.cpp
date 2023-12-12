#include "gtest/gtest.h"

#include "ascir.h"
#include "ascir_ops.h"

#include "graph_utils_ex.h"

using namespace std;
using namespace ascir;

void Construct_LoadAbsStore(ascir::Graph& graph) {
    ops::Data x("x");
    ops::Data y("y");
    graph.SetInputs({x});
    graph.SetOutputs({y});

    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto s2 = graph.CreateSizeVar("s2");

    auto z0 = graph.CreateAxis("z0", {{s0.id}});
    auto z1 = graph.CreateAxis("z1", {{s1.id}});
    auto z2 = graph.CreateAxis("z2", {{s2.id}});

    x.attr.sched.exec_order = 0;
    x.attr.sched.axis = {z0.id, z1.id, z2.id};
    x.y.dtype = ge::DT_FLOAT16;
    x.y.axis = {z0.id, z1.id, z2.id};
    x.y.repeats = {{{s0.id}}, {{s1.id}}, {{s2.id}}};
    x.y.strides = {{{s1.id, s2.id}}, {{s2.id}}, {{SIZE_ONE}}};

    ops::Load load("load");
    load.x = x;
    load.attr.sched.exec_order = 1;
    load.attr.sched.axis = {z0.id, z1.id, z2.id};
    load.y.dtype = ge::DT_FLOAT16;
    load.y.axis = {z0.id, z1.id, z2.id};
    load.y.repeats = {{{s0.id}}, {{s1.id}}, {{s2.id}}};
    load.y.strides = {{{s1.id, s2.id}}, {{s2.id}}, {{SIZE_ONE}}};

    ops::Abs abs("abs");
    abs.x = load.y;
    abs.attr.sched.exec_order = 2;
    abs.attr.sched.axis = {z0.id, z1.id, z2.id};
    abs.y.dtype = ge::DT_FLOAT16;
    abs.y.axis = {z0.id, z1.id, z2.id};
    abs.y.repeats = {{{s0.id}}, {{s1.id}}, {{s2.id}}};
    abs.y.strides = {{{s1.id, s2.id}}, {{s2.id}}, {{SIZE_ONE}}};

    ops::Store store("store");
    store.x = abs.y;
    store.attr.sched.exec_order = 3;
    store.attr.sched.axis = {z0.id, z1.id, z2.id};
    store.y.dtype = ge::DT_FLOAT16;
    store.y.axis = {z0.id, z1.id, z2.id};
    store.y.repeats = {{{s0.id}}, {{s1.id}}, {{s2.id}}};
    store.y.strides = {{{s1.id, s2.id}}, {{s2.id}}, {{SIZE_ONE}}};

    y.x = store.y;
    y.attr.sched.exec_order = 4;
    y.attr.sched.axis = {z0.id, z1.id, z2.id};
    y.y.dtype = ge::DT_FLOAT16;
    y.y.axis = {z0.id, z1.id, z2.id};
    y.y.repeats = {{{s0.id}}, {{s1.id}}, {{s2.id}}};
    y.y.strides = {{{s1.id, s2.id}}, {{s2.id}}, {{SIZE_ONE}}};

    graph.SetInputs({x});
    graph.SetOutputs({y});
}

TEST(E2E_LoadAbsStore, GraphConstruct)
{
    ascir::Graph graph("LoadAbsStore");
    Construct_LoadAbsStore(graph);

    // Connections
    auto x = graph.Find("x");
    auto load = graph.Find("load");
    auto abs = graph.Find("abs");
    auto store = graph.Find("store");
    auto y = graph.Find("y");

    ASSERT_TRUE(x.outputs[0] == load.inputs[0]);
    ASSERT_TRUE(load.outputs[0] == abs.inputs[0]);
    ASSERT_TRUE(abs.outputs[0] == store.inputs[0]);
    ASSERT_TRUE(store.outputs[0] == y.inputs[0]);

    // Same elemwise scheduler
    for (auto n : graph.GetAllNodes()) {
      auto axis = n.attr.sched.axis();
      for (int i = 0; i < axis.size(); i++) {
        EXPECT_EQ(axis[i], i);
      }
    }

    // Get size and axis from graph:
    //SizeVar s1 = graph.size_var[1];
    //EXPECT_EQ(s1.id, 1);
    //EXPECT_EQ(s1.name, "s1");
    //EXPECT_EQ(s1.type, SizeVar::SIZE_TYPE_VAR);

    //Axis z1 = graph.axis[1];
    //EXPECT_EQ(z1.id, 1);
    //EXPECT_EQ(z1.name, "z1");
    //EXPECT_EQ(z1.type, Axis::AXIS_TYPE_ORIGINAL);
    //EXPECT_EQ(z1.size.nums[0], s1.id);
}

TEST(E2E_LoadAbsStore, BlockSplit_OnZ0_ForAbs1) {
  ascir::Graph graph("LoadAbsStore");
  Construct_LoadAbsStore(graph);

  auto abs = graph.Find("abs");
  auto z0_id = abs.attr.sched.axis[0];

  auto [z0_out, z0_in] = graph.BlockSplit(z0_id);
  graph.ApplySplit(abs, z0_out.id, z0_in.id, z0_id);
}

TEST(E2E_LoadAbsStore, TileSplit_ThenBlockSplit_OnZ1_ForAbs1) {
  ascir::Graph graph("LoadAbsStore");
  Construct_LoadAbsStore(graph);

  auto abs = graph.Find("abs");
  auto z1_id = abs.attr.sched.axis[1];

  auto [z1_out, z1_in] = graph.TileSplit(z1_id);
  graph.ApplySplit(abs, z1_out.id, z1_in.id, z1_id);

  auto [z1_block_out, z1_block_in] = graph.BlockSplit(z1_out.id);
  graph.ApplySplit(abs, z1_block_out.id, z1_block_in.id, z1_out.id);

  auto new_axis = graph.MergeAxis({z1_block_out.id, z1_block_in.id});
  graph.ApplyMerge(abs, new_axis.id, {z1_block_out.id, z1_block_in.id});
}
