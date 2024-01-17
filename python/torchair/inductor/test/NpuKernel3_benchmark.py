def NpuKernel3Graph():

    import os
    if os.getenv('ASCIR_NOT_READY', None) == "1":
        return None
    from pyautofuse import ascir
    NpuKernel3Graph = ascir.HintGraph('NpuKernel3Graph')
    s0 = NpuKernel3Graph.create_size("s0")
    s1 = NpuKernel3Graph.create_size("s1")
    s2 = NpuKernel3Graph.create_size("s2")
    z0 = NpuKernel3Graph.create_axis("z0", ascir.SizeExpr([s0,s1]))
    z1 = NpuKernel3Graph.create_axis("z1", ascir.SizeExpr([s2]))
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
    sum = ascir.ops.Sum('sum')
    sum.attr.sched.exec_order = 3
    sum.attr.sched.axis = [z0, z1]
    sum.x = load.y
    sum.attr.src_dtype = ascir.dtypes.float32
    sum.attr.dst_dtype = ascir.dtypes.float32
    sum.attr.compute_type = 'reduce'
    sum.y.axis = [z0]
    sum.y.strides = [ascir.SizeExpr([])]
    sum.y.size = [ascir.SizeExpr([s0,s1])]
    store = ascir.ops.Store('store')
    store.attr.sched.exec_order = 4
    store.attr.sched.axis = [z0, z1]
    store.x = sum.y
    store.y.axis = [z0]
    store.y.strides = [ascir.SizeExpr([])]
    store.y.size = [ascir.SizeExpr([s0,s1])]
    buf2 = ascir.ops.Data('buf2')
    buf2.attr.sched.exec_order = 5
    buf2.attr.sched.axis = [z0, z1]
    buf2.y.size = [ascir.SizeExpr([]), ascir.SizeExpr([s0]), ascir.SizeExpr([s1]), ascir.SizeExpr([])]
    buf2.y.dtype = ascir.dtypes.float32
    buf2.x = store.y

    NpuKernel3Graph.set_inputs([buf1])
    NpuKernel3Graph.set_outputs([])
    return NpuKernel3Graph


if __name__ == '__main__':

    import os
    # os.environ['ASCIR_NOT_READY'] = "1"
    os.environ["NPU_CORE_TYPE"] = "ai_core-ascend910B1"
    # Construct asc graph
    graph = NpuKernel3Graph()

    # Compile and run npu kernel
    from npu_extension_for_inductor import compiler as npu_compiler
    from npu_extension_for_inductor import codegen as npu_codegen
    NpuKernel3_compiled = npu_compiler.aclnn(npu_codegen.aclnn(graph))
    def NpuKernel3(in_ptr0, *, sym_vals):
        NpuKernel3_compiled(in_ptr0, sym_vals=sym_vals)
    # Add your test code here
