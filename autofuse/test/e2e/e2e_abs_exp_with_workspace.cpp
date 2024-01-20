#include "e2e_abs_exp_with_workspace.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"

using namespace std;
using namespace ascir;
using namespace ascir::ops;

void AbsExpWorkspace_BeforeAutofuse(ascir::HintGraph &graph) {
  auto ONE = SizeExpr::One();
  auto ZERO = SizeExpr::Zero();

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  int exec_order = 0;

  Data x("x");
  x.attr.sched.exec_order = exec_order++;
  x.y.dtype = ge::DT_FLOAT16;

  Load load("load");
  load.x = x;
  load.attr.sched.exec_order = exec_order++;
  load.attr.sched.axis = {z0.id, z1.id};
  load.y.axis = {z0.id, z1.id};
  load.y.repeats = {s0, s1};
  load.y.strides = {s1, ONE};

  Abs abs("abs");
  abs.x = load.y;
  abs.attr.sched.exec_order = exec_order++;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.axis = {z0.id, z1.id};
  abs.y.repeats = {s0, s1};
  abs.y.strides = {s1, ONE};

  Store store("store");
  store.x = abs.y;
  store.attr.sched.exec_order = exec_order++;
  store.attr.sched.axis = {z0.id, z1.id};
  store.y.axis = {z0.id, z1.id};
  store.y.repeats = {s0, s1};
  store.y.strides = {s1, ONE};

  Workspace workspace("workspace");
  workspace.x = store;
  workspace.attr.sched.exec_order = exec_order++;
  workspace.attr.sched.axis = {z0.id, z1.id};
  workspace.y.dtype = ge::DT_FLOAT16;
  workspace.y.axis = {z0.id, z1.id};
  workspace.y.repeats = {s0, s1};
  workspace.y.strides = {s1, ONE};

  Load load1("load1");
  load1.x = workspace;
  load1.attr.sched.exec_order = exec_order++;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.axis = {z0.id, z1.id};
  load1.y.repeats = {s0, s1};
  load1.y.strides = {s1, ONE};

  Exp exp("exp");
  exp.x = load1.y;
  exp.attr.sched.exec_order = exec_order++;
  exp.attr.sched.axis = {z0.id, z1.id};
  exp.y.axis = {z0.id, z1.id};
  exp.y.repeats = {s0, s1};
  exp.y.strides = {s1, ONE};

  Store store1("store1");
  store1.x = exp;
  store1.attr.sched.exec_order = exec_order++;
  store1.attr.sched.axis = {z0.id, z1.id};
  store1.y.axis = {z0.id, z1.id};
  store1.y.repeats = {s0, s1};
  store1.y.strides = {s1, ONE};

  Output y("y");
  y.x = store1.y;
  y.y.dtype = ge::DT_FLOAT16;

  graph.SetInputs({x});
  graph.SetOutputs({y});
}

void AbsExpWorkspace_AfterAutofuse(ascir::ImplGraph& graph) {
  auto x = graph.Find("x");
  x.attr.hint.compute_type = COMPUTE_DATA;
  x.attr.api.type = API_TYPE_BUFFER;
  x.attr.api.unit = UNIT_NONE;

  auto load = graph.Find("load");
  load.outputs[0].dtype = ge::DT_FLOAT16;
  load.attr.hint.compute_type = COMPUTE_LOAD;
  load.attr.api.type = API_TYPE_COMPUTE;
  load.attr.api.unit = UNIT_MTE;

  auto abs = graph.Find("abs");
  abs.attr.hint.compute_type = COMPUTE_REDUCE;
  abs.outputs[0].dtype = ge::DT_FLOAT16;
  abs.attr.api.type = API_TYPE_COMPUTE;
  abs.attr.api.unit = UNIT_VECTOR;

  auto store = graph.Find("store");
  store.attr.hint.compute_type = COMPUTE_STORE;
  store.outputs[0].dtype = ge::DT_FLOAT16;
  store.attr.api.type = API_TYPE_COMPUTE;
  store.attr.api.unit = UNIT_MTE;

  auto workspace = graph.Find("workspace");
  workspace.attr.hint.compute_type = COMPUTE_WORKSPACE;
  workspace.attr.api.type = API_TYPE_BUFFER;
  workspace.attr.api.unit = UNIT_NONE;

  auto load1 = graph.Find("load1");
  load1.outputs[0].dtype = ge::DT_FLOAT16;
  load1.attr.hint.compute_type = COMPUTE_LOAD;
  load1.attr.api.type = API_TYPE_COMPUTE;
  load1.attr.api.unit = UNIT_MTE;

  auto exp = graph.Find("exp");
  exp.attr.hint.compute_type = COMPUTE_REDUCE;
  exp.outputs[0].dtype = ge::DT_FLOAT16;
  exp.attr.api.type = API_TYPE_COMPUTE;
  exp.attr.api.unit = UNIT_VECTOR;

  auto store1 = graph.Find("store1");
  store1.attr.hint.compute_type = COMPUTE_STORE;
  store1.outputs[0].dtype = ge::DT_FLOAT16;
  store1.attr.api.type = API_TYPE_COMPUTE;
  store1.attr.api.unit = UNIT_MTE;

  auto y = graph.Find("y");
  y.attr.hint.compute_type = COMPUTE_DATA;
  y.attr.api.type = API_TYPE_BUFFER;
  y.attr.api.unit = UNIT_NONE;

  // Scheduler
  auto z0 = load.attr.sched.axis[0];
  auto z1 = load.attr.sched.axis[1];

  auto [z0T, z0t] = graph.TileSplit(z0);
  auto [z0TB, z0Tb] = graph.BlockSplit(z0T.id);
  auto [z1T, z1t] = graph.TileSplit(z1);

  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Data>(node) || IsOps<Output>(node)) {
      continue;
    }

    /*ss << "  tiling_data.set_z0Tb_size(1);" << std::endl;
    ss << "  tiling_data.set_z0t_size(32);" << std::endl;
    ss << "  tiling_data.set_z1t_size(32);" << std::endl;*/

    graph.ApplySplit(node, z0T.id, z0t.id);
    graph.ApplySplit(node, z0TB.id, z0Tb.id);
    graph.ApplySplit(node, z1T.id, z1t.id);
    graph.ApplyReorder(node, {z0TB.id, z0Tb.id, z1T.id, z0t.id, z1t.id});
  }

  // Vectorized/Loop axis
  load.attr.sched.loop_axis = z1T.id;
  load.outputs[0].vectorized_axis = {z0t.id, z1t.id};

  abs.attr.sched.loop_axis = z1T.id;
  abs.outputs[0].vectorized_axis = {z0t.id, z1t.id};

  store.attr.sched.loop_axis = z1T.id;
  store.outputs[0].vectorized_axis = {z1T.id, z0t.id, z1t.id};

  load1.attr.sched.loop_axis = z1T.id;
  load1.outputs[0].vectorized_axis = {z0t.id, z1t.id};

  exp.attr.sched.loop_axis = z1T.id;
  exp.outputs[0].vectorized_axis = {z0t.id, z1t.id};

  store1.attr.sched.loop_axis = z1T.id;
  store1.outputs[0].vectorized_axis = {z0t.id, z1t.id};

  // Que/Buf alloc
  x.outputs[0].mem.tensor_id = 0;
  x.outputs[0].mem.alloc_type = ALLOC_TYPE_GLOBAL;
  x.outputs[0].mem.hardware = MEM_HARDWARE_GM;
  x.outputs[0].mem.position = POSITION_GM;
  x.outputs[0].buf.id = ID_NONE;
  x.outputs[0].que.id = ID_NONE;
  x.outputs[0].opt.ref_tensor = ID_NONE;
  x.outputs[0].opt.merge_scope = ID_NONE;

  load.outputs[0].mem.tensor_id = 1;
  load.outputs[0].mem.alloc_type = ALLOC_TYPE_QUEUE;
  load.outputs[0].mem.hardware = MEM_HARDWARE_UB;
  load.outputs[0].mem.position = POSITION_VECIN;
  load.outputs[0].buf.id = ID_NONE;
  load.outputs[0].que.id = 0;
  load.outputs[0].que.depth = 2;
  load.outputs[0].que.buf_num = 2;
  load.outputs[0].opt.ref_tensor = ID_NONE;
  load.outputs[0].opt.merge_scope = ID_NONE;

  abs.outputs[0].mem.tensor_id = 2;
  abs.outputs[0].mem.alloc_type = ALLOC_TYPE_QUEUE;
  abs.outputs[0].mem.hardware = MEM_HARDWARE_UB;
  abs.outputs[0].mem.position = POSITION_VECOUT;
  abs.outputs[0].buf.id = ID_NONE;
  abs.outputs[0].que.id = 1;
  abs.outputs[0].que.depth = 2;
  abs.outputs[0].que.buf_num = 2;
  abs.outputs[0].opt.ref_tensor = ID_NONE;
  abs.outputs[0].opt.merge_scope = ID_NONE;

  store.outputs[0].mem.tensor_id = 3;
  store.outputs[0].mem.alloc_type = ALLOC_TYPE_GLOBAL;
  store.outputs[0].mem.hardware = MEM_HARDWARE_GM;
  store.outputs[0].mem.position = POSITION_GM;
  store.outputs[0].buf.id = ID_NONE;
  store.outputs[0].que.id = ID_NONE;
  store.outputs[0].opt.ref_tensor = ID_NONE;
  store.outputs[0].opt.merge_scope = ID_NONE;

  workspace.outputs[0].mem.tensor_id = 4;
  workspace.outputs[0].mem.alloc_type = ALLOC_TYPE_GLOBAL;
  workspace.outputs[0].mem.hardware = MEM_HARDWARE_GM;
  workspace.outputs[0].mem.position = POSITION_GM;
  workspace.outputs[0].buf.id = ID_NONE;
  workspace.outputs[0].que.id = ID_NONE;
  workspace.outputs[0].opt.ref_tensor = ID_NONE;
  workspace.outputs[0].opt.merge_scope = ID_NONE;

  load1.outputs[0].mem.tensor_id = 5;
  load1.outputs[0].mem.alloc_type = ALLOC_TYPE_QUEUE;
  load1.outputs[0].mem.hardware = MEM_HARDWARE_UB;
  load1.outputs[0].mem.position = POSITION_VECIN;
  load1.outputs[0].buf.id = ID_NONE;
  load1.outputs[0].que.id = 2;
  load1.outputs[0].que.depth = 2;
  load1.outputs[0].que.buf_num = 2;
  load1.outputs[0].opt.ref_tensor = ID_NONE;
  load1.outputs[0].opt.merge_scope = ID_NONE;

  exp.outputs[0].mem.tensor_id = 6;
  exp.outputs[0].mem.alloc_type = ALLOC_TYPE_QUEUE;
  exp.outputs[0].mem.hardware = MEM_HARDWARE_UB;
  exp.outputs[0].mem.position = POSITION_VECOUT;
  exp.outputs[0].buf.id = ID_NONE;
  exp.outputs[0].que.id = 3;
  exp.outputs[0].que.depth = 2;
  exp.outputs[0].que.buf_num = 2;
  exp.outputs[0].opt.ref_tensor = ID_NONE;
  exp.outputs[0].opt.merge_scope = ID_NONE;

  store1.outputs[0].mem.tensor_id = 7;
  store1.outputs[0].mem.alloc_type = ALLOC_TYPE_GLOBAL;
  store1.outputs[0].mem.hardware = MEM_HARDWARE_GM;
  store1.outputs[0].mem.position = POSITION_GM;
  store1.outputs[0].buf.id = ID_NONE;
  store1.outputs[0].que.id = ID_NONE;
  store1.outputs[0].opt.ref_tensor = ID_NONE;
  store1.outputs[0].opt.merge_scope = ID_NONE;
}
