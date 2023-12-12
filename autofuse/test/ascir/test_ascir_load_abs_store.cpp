#include "gtest/gtest.h"

#include "ascir.h"
#include "ascir_ops.h"

using namespace ascir;
TEST(E2E_LoadAbsStore, GraphConstruct)
{
    ascir::Graph graph("LoadAbsStore");

    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto s2 = graph.CreateSizeVar("s2");

    auto z0 = graph.CreateAxis("z0");
    auto z1 = graph.CreateAxis("z1");
    auto z2 = graph.CreateAxis("z2");

    ops::Data x("x");
    x.sched.order = 0;
    x.sched.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    x.output.dtype = ge::DT_FLOAT16;
    x.output.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    x.output.repeats_num = {{s0.size_id}, {s1.size_id}, {s2.size_id}};
    x.output.repeats_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};
    x.output.strides_num = {{s1.size_id, s2.size_id}, {s2.size_id}, SIZE_ONE};
    x.output.strides_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};

    ops::Load load("load");
    load.x = x.output;
    load.sched.order = 1;
    load.sched.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    load.y.dtype = ge::DT_FLOAT16;
    load.y.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    load.y.repeats_num = {{s0.size_id}, {s1.size_id}, {s2.size_id}};
    load.y.repeats_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};
    load.y.strides_num = {{s1.size_id, s2.size_id}, {s2.size_id}, SIZE_ONE};
    load.y.strides_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};

    ops::Abs abs("abs");
    abs.x = load.y;
    abs.sched.order = 2;
    abs.sched.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    abs.y.dtype = ge::DT_FLOAT16;
    abs.y.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    abs.y.repeats_num = {{s0.size_id}, {s1.size_id}, {s2.size_id}};
    abs.y.repeats_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};
    abs.y.strides_num = {{s1.size_id, s2.size_id}, {s2.size_id}, SIZE_ONE};
    abs.y.strides_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};

    ops::Store store("store");
    store.x = abs.y;
    store.sched.order = 3;
    store.sched.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    store.y.dtype = ge::DT_FLOAT16;
    store.y.axis = {z0.axis_id, z1.axis_id, z2.axis_id};
    store.y.repeats_num = {{s0.size_id}, {s1.size_id}, {s2.size_id}};
    store.y.repeats_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};
    store.y.strides_num = {{s1.size_id, s2.size_id}, {s2.size_id}, SIZE_ONE};
    store.y.strides_den = {SIZE_ONE, SIZE_ONE, SIZE_ONE};
}

TEST(E2E_LoadAbsStore, BlockSplit_OnZ0_ForAbs1) {

}

TEST(E2E_LoadAbsStore, TileSplit_ThenBlockSplit_OnZ1_ForAbs1) {

}
