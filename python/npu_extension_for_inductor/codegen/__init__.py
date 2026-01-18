from npu_extension_for_inductor.common.asc_graph import FusedASCGraph


def codegen_kernel_def(graph: FusedASCGraph) -> str:
    from ._asc_codegen import codegen_kernel_def as _codegen_kernel_def
    return _codegen_kernel_def(graph)


def codegen_cpp_wrapper(graph: FusedASCGraph) -> str:
    from ._asc_codegen import codegen_cpp_wrapper as _codegen_cpp_wrapper
    return _codegen_cpp_wrapper(graph)


def codegen_pgo_def(graph: FusedASCGraph) -> str:
    from ._asc_codegen import codegen_pgo_def as _codegen_pgo_def
    return _codegen_pgo_def(graph)
