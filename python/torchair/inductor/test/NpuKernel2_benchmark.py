def NpuKernel2Graph():

    import os
    if os.getenv('ASCIR_NOT_READY', None) == "1":
        return None
    from pyautofuse import ascir
    NpuKernel2Graph = ascir.HintGraph('NpuKernel2Graph')
    s0 = NpuKernel2Graph.create_size("s0")
    s1 = NpuKernel2Graph.create_size("s1")
    s2 = NpuKernel2Graph.create_size("s2")
    z0 = NpuKernel2Graph.create_axis("z0", ascir.SizeExpr([s0,s1]))
    z1 = NpuKernel2Graph.create_axis("z1", ascir.SizeExpr([s2]))
    size_vars = ascir.ops.Data('size_vars')
    size_vars.attr.sched.exec_order = 0
    size_vars.attr.sched.axis = []
    size_vars.y.size = [ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([s2])]
    arg3_1 = ascir.ops.Data('arg3_1')
    arg3_1.attr.sched.exec_order = 1
    arg3_1.attr.sched.axis = [z0, z1]
    arg3_1.y.size = [ascir.SizeExpr([s0,s1,s2])]
    arg3_1.y.dtype = ascir.dtypes.float16
    load = ascir.ops.Load('load')
    load.attr.sched.exec_order = 2
    load.attr.sched.axis = [z0, z1]
    load.x = arg3_1.y
    load.y.axis = [z0, z1]
    load.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    todtype = ascir.ops.ToDtype('todtype')
    todtype.attr.sched.exec_order = 3
    todtype.attr.sched.axis = [z0, z1]
    todtype.x = load.y
    todtype.attr.src = None
    todtype.attr.dst = ascir.dtypes.float32
    buf0 = ascir.ops.Data('buf0')
    buf0.attr.sched.exec_order = 4
    buf0.attr.sched.axis = [z0, z1]
    buf0.y.size = [ascir.SizeExpr([s0,s1])]
    buf0.y.dtype = ascir.dtypes.float32
    load1 = ascir.ops.Load('load1')
    load1.attr.sched.exec_order = 5
    load1.attr.sched.axis = [z0, z1]
    load1.x = buf0.y
    load1.y.axis = [z0, z1]
    load1.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load1.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    broadcast = ascir.ops.Broadcast('broadcast')
    broadcast.attr.sched.exec_order = 6
    broadcast.attr.sched.axis = [z0, z1]
    broadcast.x = load1.y
    broadcast.y.axis = [z0, z1]
    broadcast.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    broadcast.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    sub = ascir.ops.Sub('sub')
    sub.attr.sched.exec_order = 7
    sub.attr.sched.axis = [z0, z1]
    sub.x1 = todtype.y
    sub.x2 = broadcast.y
    exp = ascir.ops.Exp('exp')
    exp.attr.sched.exec_order = 8
    exp.attr.sched.axis = [z0, z1]
    exp.x = sub.y
    store = ascir.ops.Store('store')
    store.attr.sched.exec_order = 9
    store.attr.sched.axis = [z0, z1]
    store.x = exp.y
    store.y.axis = [z0, z1]
    store.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    store.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    buf1 = ascir.ops.Data('buf1')
    buf1.attr.sched.exec_order = 10
    buf1.attr.sched.axis = [z0, z1]
    buf1.y.size = [ascir.SizeExpr([]), ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([s2])]
    buf1.y.dtype = ascir.dtypes.float32
    buf1.x = store.y

    NpuKernel2Graph.set_inputs([arg3_1, buf0])
    NpuKernel2Graph.set_outputs([])
    return NpuKernel2Graph


if __name__ == '__main__':

    import os
    # os.environ['ASCIR_NOT_READY'] = "1"
    os.environ["NPU_CORE_TYPE"] = "ai_core-ascend910B1"
    # Construct asc graph
    graph = NpuKernel2Graph()

    # Compile and run npu kernel
    from npu_extension_for_inductor import compiler as npu_compiler
    from npu_extension_for_inductor import codegen as npu_codegen
    NpuKernel2_compiled = npu_compiler.aclnn(npu_codegen.aclnn(graph))
    def NpuKernel2(in_ptr0, in_ptr1, *, sym_vals):
        NpuKernel2_compiled(in_ptr0, in_ptr1, sym_vals=sym_vals)
    # Add your test code here
