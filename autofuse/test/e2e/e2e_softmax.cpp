#include "ascir.h"
#include "ascir_ops.h"

using namespace ascir;
using namespace ascir::ops;

void Softmax_BeforeAutofuse(ascir::HintGraph &graph) {
  auto ONE = SizeExpr::One();
  auto ZERO = SizeExpr::Zero();

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto s3 = graph.CreateSizeVar("s3");

  auto z0 = graph.CreateAxis("z0", s0 * s1 * s2);
  auto z1 = graph.CreateAxis("z1", s3);

  auto axis = {z0.id, z1.id};

  int exec_order = 0;

  // buf0
  Data size_vars("size_vars");
  size_vars.attr.sched.exec_order = exec_order++;

  Data arg4_1("arg4_1");
  arg4_1.attr.sched.exec_order = exec_order++;
  arg4_1.attr.sched.axis = axis;
  arg4_1.y.dtype = ge::DT_FLOAT16;

  Load load("load");
  load.attr.sched.exec_order = exec_order++;
  load.attr.sched.axis = axis;
  load.x = arg4_1;
  load.y.axis = axis;
  load.y.strides = {s3, ONE};
  load.y.repeats = {s0*s1*s2, s3};

  Cast cast("cast");
  cast.attr.sched.exec_order = exec_order++;
  cast.attr.sched.axis = axis;
  cast.x = load;
  cast.dst_type = ge::DT_FLOAT;
  cast.y.axis = axis;
  cast.y.strides = {s3, ONE};
  cast.y.repeats = {s0*s1*s2, s3};

  Max max("max");
  max.attr.sched.exec_order = exec_order++;
  max.attr.sched.axis = axis;
  max.x = cast.y;
  max.attr.hint.compute_type = ascir::COMPUTE_REDUCE;
  max.y.axis = axis;
  max.y.strides = {ONE, ZERO};
  max.y.repeats = {s0*s1*s2, s3};

  Store store("store");
  store.attr.sched.exec_order = exec_order++;
  store.attr.sched.axis = axis;
  store.x = max.y;
  store.y.axis = axis;
  store.y.strides = {ONE, ZERO};
  store.y.repeats = {s0*s1*s2, s3};

  Workspace buf0("buf0");
  buf0.attr.sched.exec_order = exec_order++;
  buf0.attr.sched.axis = axis;
  buf0.x = store.y;
  buf0.y.dtype = ge::DT_FLOAT;
  buf0.y.repeats = {s0*s1*s2, s3};

  // buf1
  Load load1("load1");
  load1.attr.sched.exec_order = exec_order++;
  load1.attr.sched.axis = axis;
  load1.x = arg4_1;
  load1.y.axis = axis;
  load1.y.strides = {s3, ONE};
  load1.y.repeats = {s0*s1*s2, s3};

  Cast cast1("cast1");
  cast1.attr.sched.exec_order = exec_order++;
  cast1.attr.sched.axis = axis;
  cast1.x = load1;
  cast1.dst_type = ge::DT_FLOAT;
  cast1.y.axis = axis;
  cast1.y.strides = {s3, ONE};
  cast1.y.repeats = {s0*s1*s2, s3};

  Load load2("load2");
  load2.attr.sched.exec_order = exec_order++;
  load2.attr.sched.axis = axis;
  load2.x = buf0.y;
  load2.y.axis = axis;
  load2.y.strides = {ONE, ZERO};
  load2.y.repeats = {s0*s1*s2, s3};

  Broadcast broadcast("broadcast");
  broadcast.attr.sched.exec_order = exec_order++;
  broadcast.attr.sched.axis = axis;
  broadcast.x = load2.y;
  broadcast.y.axis = axis;
  broadcast.y.strides = {s3, ONE};
  broadcast.y.repeats = {s0*s1*s2, s3};

  Sub sub("sub");
  sub.attr.sched.exec_order = exec_order++;
  sub.attr.sched.axis = axis;
  sub.x1 = cast1.y;
  sub.x2 = broadcast.y;
  sub.y.axis = axis;
  sub.y.strides = {s3, ONE};
  sub.y.repeats = {s0*s1*s2, s3};

  Exp exp("exp");
  exp.attr.sched.exec_order = exec_order++;
  exp.attr.sched.axis = axis;
  exp.x = sub.y;
  exp.y.axis = axis;
  exp.y.strides = {s3, ONE};
  exp.y.repeats = {s0*s1*s2, s3};

  Store store1("store1");
  store1.attr.sched.exec_order = exec_order++;
  store1.attr.sched.axis = axis;
  store1.x = exp.y;
  store1.y.axis = axis;
  store1.y.strides = {s3, ONE};
  store1.y.repeats = {s0*s1*s2, s3};

  Workspace buf1("buf1");
  buf1.attr.sched.exec_order = exec_order++;
  buf1.attr.sched.axis = axis;
  buf1.x = store1.y;
  buf1.y.dtype = ge::DT_FLOAT;

  Load load3("load3");
  load3.attr.sched.exec_order = exec_order++;
  load3.attr.sched.axis = axis;
  load3.x = buf1;
  load3.y.axis = axis;
  load3.y.strides = {s3, ONE};
  load3.y.repeats = {s0*s1*s2, s3};

  Sum sum("sum");
  sum.attr.sched.exec_order = exec_order++;
  sum.attr.sched.axis = axis;
  sum.x = load3.y;
  sum.attr.hint.compute_type = ascir::COMPUTE_REDUCE;
  sum.y.axis = axis;
  sum.y.strides = {ONE, ZERO};
  sum.y.repeats = {s0*s1*s2, s3};

  Store store2("store2");
  store2.attr.sched.exec_order = exec_order++;
  store2.attr.sched.axis = axis;
  store2.x = sum.y;
  store2.y.axis = axis;
  store2.y.strides = {ONE, ZERO};
  store2.y.repeats = {s0*s1*s2, s3};

  Workspace buf2("buf2");
  buf2.attr.sched.exec_order = exec_order++;
  buf2.attr.sched.axis = axis;
  buf2.x = store2.y;
  buf2.y.dtype = ge::DT_FLOAT;

  Load load4("load4");
  load4.attr.sched.exec_order = exec_order++;
  load4.attr.sched.axis = axis;
  load4.x = buf1;
  load4.y.axis = axis;
  load4.y.strides = {s3, ONE};
  load4.y.repeats = {s0*s1*s2, s3};

  Load load5("load5");
  load5.attr.sched.exec_order = exec_order++;
  load5.attr.sched.axis = axis;
  load5.x = buf2;
  load5.y.axis = axis;
  load5.y.strides = {ONE, ZERO};
  load5.y.repeats = {s0*s1*s2, s3};

  Broadcast broadcast1("broadcast1");
  broadcast1.attr.sched.exec_order = exec_order++;
  broadcast1.attr.sched.axis = axis;
  broadcast1.x = load5.y;
  broadcast1.y.axis = axis;
  broadcast1.y.strides = {s3, ONE};
  broadcast1.y.repeats = {s0 * s1 * s2, s3};

  Div div("div");
  div.attr.sched.exec_order = exec_order++;
  div.attr.sched.axis = axis;
  div.x1 = load4.y;
  div.x2 = broadcast1.y;
  div.y.axis = axis;
  div.y.strides = {s3, ONE};
  div.y.repeats = {s0*s1*s2, s3};

  Cast cast2("cast2");
  cast2.attr.sched.exec_order = exec_order++;
  cast2.attr.sched.axis = axis;
  cast2.x = div.y;
  cast2.dst_type = ge::DT_FLOAT16;
  cast2.y.axis = axis;
  cast2.y.strides = {s3, ONE};
  cast2.y.repeats = {s0*s1*s2, s3};

  Store store3("store3");
  store3.attr.sched.exec_order = exec_order++;
  store3.attr.sched.axis = axis;
  store3.x = cast2.y;
  store3.y.axis = axis;
  store3.y.strides = {s3, ONE};
  store3.y.repeats = {s0*s1*s2, s3};

  Output buf3("buf3");
  buf3.attr.sched.axis = axis;
  buf3.attr.sched.exec_order = exec_order++;
  buf3.x = store3.y;
  buf3.y.dtype = ge::DT_FLOAT16;

  graph.SetInputs({size_vars, arg4_1});
  graph.SetOutputs({buf3});
}
