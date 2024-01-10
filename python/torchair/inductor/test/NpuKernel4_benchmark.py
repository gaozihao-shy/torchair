def NpuKernel4Graph():

    import os
    if os.getenv('ASCIR_NOT_READY', None) == "1":
        return None
    from pyautofuse import ascir
    NpuKernel4Graph = ascir.HintGraph('NpuKernel4Graph')
    s0 = NpuKernel4Graph.create_size("s0")
    s1 = NpuKernel4Graph.create_size("s1")
    s2 = NpuKernel4Graph.create_size("s2")
    z0 = NpuKernel4Graph.create_axis("z0", ascir.SizeExpr([s0,s1]))
    z1 = NpuKernel4Graph.create_axis("z1", ascir.SizeExpr([s2]))
    size_vars = ascir.ops.Data('size_vars')
    size_vars.attr.sched.exec_order = 0
    size_vars.attr.sched.axis = []
    size_vars.y.size = [ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([s2])]
    buf1 = ascir.ops.Data('buf1')
    buf1.attr.sched.exec_order = 1
    buf1.attr.sched.axis = [z0, z1]
    buf1.y.size = [ascir.SizeExpr([s0,s1,s2])]
    buf1.y.dtype = ascir.dtypes.float32
    load = ascir.ops.Load('load')
    load.attr.sched.exec_order = 2
    load.attr.sched.axis = [z0, z1]
    load.x = buf1.y
    load.y.axis = [z0, z1]
    load.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    buf2 = ascir.ops.Data('buf2')
    buf2.attr.sched.exec_order = 3
    buf2.attr.sched.axis = [z0, z1]
    buf2.y.size = [ascir.SizeExpr([s0,s1])]
    buf2.y.dtype = ascir.dtypes.float32
    load1 = ascir.ops.Load('load1')
    load1.attr.sched.exec_order = 4
    load1.attr.sched.axis = [z0, z1]
    load1.x = buf2.y
    load1.y.axis = [z0, z1]
    load1.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    load1.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    broadcast = ascir.ops.Broadcast('broadcast')
    broadcast.attr.sched.exec_order = 5
    broadcast.attr.sched.axis = [z0, z1]
    broadcast.x = load1.y
    broadcast.y.axis = [z0, z1]
    broadcast.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    broadcast.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    div = ascir.ops.Div('div')
    div.attr.sched.exec_order = 6
    div.attr.sched.axis = [z0, z1]
    div.x1 = load.y
    div.x2 = broadcast.y
    todtype = ascir.ops.ToDtype('todtype')
    todtype.attr.sched.exec_order = 7
    todtype.attr.sched.axis = [z0, z1]
    todtype.x = div.y
    todtype.attr.src = None
    todtype.attr.dst = ascir.dtypes.float16
    store = ascir.ops.Store('store')
    store.attr.sched.exec_order = 8
    store.attr.sched.axis = [z0, z1]
    store.x = todtype.y
    store.y.axis = [z0, z1]
    store.y.strides = [ascir.SizeExpr([s2]), ascir.SizeExpr([])]
    store.y.size = [ascir.SizeExpr([s0,s1]), ascir.SizeExpr([s2])]
    buf3 = ascir.ops.Data('buf3')
    buf3.attr.sched.exec_order = 9
    buf3.attr.sched.axis = [z0, z1]
    buf3.y.size = [ascir.SizeExpr([]), ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([s2])]
    buf3.y.dtype = ascir.dtypes.float16
    buf3.x = store.y

    NpuKernel4Graph.set_inputs([buf1, buf2])
    NpuKernel4Graph.set_outputs([buf3])
    return NpuKernel4Graph


if __name__ == '__main__':

    import os
    # os.environ['ASCIR_NOT_READY'] = "1"
    os.environ["NPU_CORE_TYPE"] = "ai_core-ascend910B1"
    # Construct asc graph
    graph = NpuKernel4Graph()

    # Compile and run npu kernel
    from npu_extension_for_inductor import compiler as npu_compiler
    from npu_extension_for_inductor import codegen as npu_codegen
    NpuKernel4_compiled = npu_compiler.aclnn(npu_codegen.aclnn(graph))
    def NpuKernel4(in_ptr0, in_ptr1, out_ptr0, *, sym_vals):
        NpuKernel4_compiled(in_ptr0, in_ptr1, out_ptr0, sym_vals=sym_vals)
    # Add your test code here
