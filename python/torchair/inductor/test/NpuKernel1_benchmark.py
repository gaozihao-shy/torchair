def NpuKernel1Graph():

    import os
    if os.getenv('ASCIR_NOT_READY', None) == "1":
        return None
    from pyautofuse import ascir
    NpuKernel1Graph = ascir.HintGraph('NpuKernel1Graph')
    s0 = NpuKernel1Graph.create_size("s0")
    s1 = NpuKernel1Graph.create_size("s1")
    s2 = NpuKernel1Graph.create_size("s2")
    z0 = NpuKernel1Graph.create_axis("z0", ascir.SizeExpr([s0,s1]))
    z1 = NpuKernel1Graph.create_axis("z1", ascir.SizeExpr([s2]))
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
    max = ascir.ops.Max('max')
    max.attr.sched.exec_order = 4
    max.attr.sched.axis = [z0, z1]
    max.x = todtype.y
    max.attr.src_dtype = ascir.dtypes.float32
    max.attr.dst_dtype = ascir.dtypes.float32
    max.attr.compute_type = 'reduce'
    max.y.axis = [z0]
    max.y.strides = [ascir.SizeExpr([])]
    max.y.size = [ascir.SizeExpr([s0,s1])]
    store = ascir.ops.Store('store')
    store.attr.sched.exec_order = 5
    store.attr.sched.axis = [z0, z1]
    store.x = max.y
    store.y.axis = [z0]
    store.y.strides = [ascir.SizeExpr([])]
    store.y.size = [ascir.SizeExpr([s0,s1])]
    buf0 = ascir.ops.Data('buf0')
    buf0.attr.sched.exec_order = 6
    buf0.attr.sched.axis = [z0, z1]
    buf0.y.size = [ascir.SizeExpr([]), ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([])]
    buf0.y.dtype = ascir.dtypes.float32
    buf0.x = store.y
    load1 = ascir.ops.Load('load1')
    load1.attr.sched.exec_order = 7
    load1.attr.sched.axis = [z0, z1]
    load1.x = arg3_1.y
    load1.y.axis = [z0, z1]
    load1.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load1.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    todtype1 = ascir.ops.ToDtype('todtype1')
    todtype1.attr.sched.exec_order = 8
    todtype1.attr.sched.axis = [z0, z1]
    todtype1.x = load1.y
    todtype1.attr.src = None
    todtype1.attr.dst = ascir.dtypes.float32
    load2 = ascir.ops.Load('load2')
    load2.attr.sched.exec_order = 9
    load2.attr.sched.axis = [z0, z1]
    load2.x = buf0.y
    load2.y.axis = [z0, z1]
    load2.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load2.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    broadcast = ascir.ops.Broadcast('broadcast')
    broadcast.attr.sched.exec_order = 10
    broadcast.attr.sched.axis = [z0, z1]
    broadcast.x = load2.y
    broadcast.y.axis = [z0, z1]
    broadcast.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    broadcast.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    sub = ascir.ops.Sub('sub')
    sub.attr.sched.exec_order = 11
    sub.attr.sched.axis = [z0, z1]
    sub.x1 = todtype1.y
    sub.x2 = broadcast.y
    exp = ascir.ops.Exp('exp')
    exp.attr.sched.exec_order = 12
    exp.attr.sched.axis = [z0, z1]
    exp.x = sub.y
    store1 = ascir.ops.Store('store1')
    store1.attr.sched.exec_order = 13
    store1.attr.sched.axis = [z0, z1]
    store1.x = exp.y
    store1.y.axis = [z0, z1]
    store1.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    store1.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    buf1 = ascir.ops.Data('buf1')
    buf1.attr.sched.exec_order = 14
    buf1.attr.sched.axis = [z0, z1]
    buf1.y.size = [ascir.SizeExpr([]), ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([s2])]
    buf1.y.dtype = ascir.dtypes.float32
    buf1.x = store1.y
    load3 = ascir.ops.Load('load3')
    load3.attr.sched.exec_order = 15
    load3.attr.sched.axis = [z0, z1]
    load3.x = buf1.y
    load3.y.axis = [z0, z1]
    load3.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load3.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    sum = ascir.ops.Sum('sum')
    sum.attr.sched.exec_order = 16
    sum.attr.sched.axis = [z0, z1]
    sum.x = load3.y
    sum.attr.src_dtype = ascir.dtypes.float32
    sum.attr.dst_dtype = ascir.dtypes.float32
    sum.attr.compute_type = 'reduce'
    sum.y.axis = [z0]
    sum.y.strides = [ascir.SizeExpr([])]
    sum.y.size = [ascir.SizeExpr([s0,s1])]
    store2 = ascir.ops.Store('store2')
    store2.attr.sched.exec_order = 17
    store2.attr.sched.axis = [z0, z1]
    store2.x = sum.y
    store2.y.axis = [z0]
    store2.y.strides = [ascir.SizeExpr([])]
    store2.y.size = [ascir.SizeExpr([s0,s1])]
    buf2 = ascir.ops.Data('buf2')
    buf2.attr.sched.exec_order = 18
    buf2.attr.sched.axis = [z0, z1]
    buf2.y.size = [ascir.SizeExpr([]), ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([])]
    buf2.y.dtype = ascir.dtypes.float32
    buf2.x = store2.y
    load4 = ascir.ops.Load('load4')
    load4.attr.sched.exec_order = 19
    load4.attr.sched.axis = [z0, z1]
    load4.x = buf1.y
    load4.y.axis = [z0, z1]
    load4.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load4.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    load5 = ascir.ops.Load('load5')
    load5.attr.sched.exec_order = 20
    load5.attr.sched.axis = [z0, z1]
    load5.x = buf2.y
    load5.y.axis = [z0, z1]
    load5.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load5.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    broadcast1 = ascir.ops.Broadcast('broadcast1')
    broadcast1.attr.sched.exec_order = 21
    broadcast1.attr.sched.axis = [z0, z1]
    broadcast1.x = load5.y
    broadcast1.y.axis = [z0, z1]
    broadcast1.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    broadcast1.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    div = ascir.ops.Div('div')
    div.attr.sched.exec_order = 22
    div.attr.sched.axis = [z0, z1]
    div.x1 = load4.y
    div.x2 = broadcast1.y
    todtype2 = ascir.ops.ToDtype('todtype2')
    todtype2.attr.sched.exec_order = 23
    todtype2.attr.sched.axis = [z0, z1]
    todtype2.x = div.y
    todtype2.attr.src = None
    todtype2.attr.dst = ascir.dtypes.float16
    store3 = ascir.ops.Store('store3')
    store3.attr.sched.exec_order = 24
    store3.attr.sched.axis = [z0, z1]
    store3.x = todtype2.y
    store3.y.axis = [z0, z1]
    store3.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    store3.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    buf3 = ascir.ops.Data('buf3')
    buf3.attr.sched.exec_order = 25
    buf3.attr.sched.axis = [z0, z1]
    buf3.y.size = [ascir.SizeExpr([]), ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([s2])]
    buf3.y.dtype = ascir.dtypes.float16
    buf3.x = store3.y

    NpuKernel1Graph.set_inputs([arg3_1])
    NpuKernel1Graph.set_outputs([buf3])
    return NpuKernel1Graph


if __name__ == '__main__':

    import os
    # os.environ['ASCIR_NOT_READY'] = "1"
    os.environ["NPU_CORE_TYPE"] = "ai_core-ascend910B1"
    # Construct asc graph
    graph = NpuKernel1Graph()

    # Compile and run npu kernel
    from npu_extension_for_inductor import compiler as npu_compiler
    from npu_extension_for_inductor import codegen as npu_codegen
    NpuKernel1_compiled = npu_compiler.aclnn(npu_codegen.aclnn(graph))
    def NpuKernel1(in_ptr0, out_ptr3, *, sym_vals):
        NpuKernel1_compiled(in_ptr0, out_ptr3, sym_vals=sym_vals)
    # Add your test code here
