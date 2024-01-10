def NpuKernel0Graph():

    import os
    if os.getenv('ASCIR_NOT_READY', None) == "1":
        return None
    from pyautofuse import ascir
    NpuKernel0Graph = ascir.HintGraph('NpuKernel0Graph')
    s0 = NpuKernel0Graph.create_size("s0")
    s1 = NpuKernel0Graph.create_size("s1")
    z0 = NpuKernel0Graph.create_axis("z0", ascir.SizeExpr([s0,s1]))
    size_vars = ascir.ops.Data('size_vars')
    size_vars.attr.sched.exec_order = 0
    size_vars.attr.sched.axis = []
    size_vars.y.size = [ascir.SizeExpr([s0]), ascir.SizeExpr([s1])]
    arg2_1 = ascir.ops.Data('arg2_1')
    arg2_1.attr.sched.exec_order = 1
    arg2_1.attr.sched.axis = [z0]
    arg2_1.y.size = [ascir.SizeExpr([s0,s1])]
    arg2_1.y.dtype = ascir.dtypes.float16
    load = ascir.ops.Load('load')
    load.attr.sched.exec_order = 2
    load.attr.sched.axis = [z0]
    load.x = arg2_1.y
    load.y.axis = [z0]
    load.y.strides = [ascir.SizeExpr([])]
    load.y.size = [ascir.SizeExpr([s0,s1])]
    abs = ascir.ops.Abs('abs')
    abs.attr.sched.exec_order = 3
    abs.attr.sched.axis = [z0]
    abs.x = load.y
    store = ascir.ops.Store('store')
    store.attr.sched.exec_order = 4
    store.attr.sched.axis = [z0]
    store.x = abs.y
    store.y.axis = [z0]
    store.y.strides = [ascir.SizeExpr([])]
    store.y.size = [ascir.SizeExpr([s0,s1])]
    buf0 = ascir.ops.Data('buf0')
    buf0.attr.sched.exec_order = 5
    buf0.attr.sched.axis = [z0]
    buf0.y.size = [ascir.SizeExpr([s0]), ascir.SizeExpr([s1])]
    buf0.y.dtype = ascir.dtypes.float16
    buf0.x = store.y

    NpuKernel0Graph.set_inputs([arg2_1])
    NpuKernel0Graph.set_outputs([buf0])
    return NpuKernel0Graph


if __name__ == '__main__':

    import os
    # os.environ['ASCIR_NOT_READY'] = "1"
    os.environ["NPU_CORE_TYPE"] = "ai_core-ascend910B1"
    # Construct asc graph
    graph = NpuKernel0Graph()

    # Compile and run npu kernel
    from npu_extension_for_inductor import compiler as npu_compiler
    from npu_extension_for_inductor import codegen as npu_codegen
    NpuKernel0_compiled = npu_compiler.aclnn(npu_codegen.aclnn(graph))
    def NpuKernel0(in_ptr0, out_ptr0, *, sym_vals):
        NpuKernel0_compiled(in_ptr0, out_ptr0, sym_vals=sym_vals)
    # Add your test code here
