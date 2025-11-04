from contextlib import contextmanager
import os
from torch._dynamo.utils import get_debug_dir
from torch._functorch.aot_autograd import get_aot_graph_name

import threading
compiler_status = threading.local()
from torchair.core.utils import logger 
from torch.fx.graph_module import GraphModule
from torchair._ge_concrete_graph.utils import dump_graph
from torchair.ge._ge_graph import GeGraph

def check_debug_dir(dir_path: str):
    """
    Check if the debug directory exists, if not, create it.
    """
    if not isinstance(dir_path, str):
        raise TypeError(
            f"dir_path must be a string, got {type(dir_path).__name__}"
        )
    if len(dir_path.strip()) == 0:
        raise ValueError("dir_path cannot be an empty string")

    if not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)
    return dir_path

def dump_fx2txt(gm, file_name, folder_path: str = None, check_exists: bool = False):
    """
    Save the FX graph.
    """
    if not isinstance(check_exists, bool):
        raise TypeError(
            f"check_exists must be a bool, got {type(check_exists).__name__}"
        )
    if check_exists:
        check_debug_dir(folder_path)
    graph_str = gm.print_readable(
        print_output=False,
        include_stride=True,
        include_device=True
    )
    with open(os.path.join(folder_path, file_name), "w", encoding="utf-8") as f:
        f.write(graph_str)


class DebugCompilerContext:
    """
    A context manager class for creating and managing debug directories during compiler execution
    """

    def __init__(self, compiler_type, folder_path) -> None:
        self._counter = 0
        self._compiler_type = compiler_type
        self._path = os.path.join(folder_path, f"{self._compiler_type}")

    def __enter__(self) -> None:
        check_debug_dir(self._path)
        return self

    def dump_fx_graph(self, gm, name):
        file_name = f"{self._counter:03d}_aot_{self._compiler_type}_{name}.txt"
        dump_fx2txt(gm, file_name, self._path)
        self._counter += 1

    def dump_ge_graph(self, graph, pass_name):
        output_file_path = self._path
        file_name = f"{self._counter:03d}_aot_{self._compiler_type}_{pass_name}.pbtxt"
        dump_graph(os.path.join(output_file_path, file_name), graph)
        self._counter += 1

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        logger.debug('DebugCompilerContext save success to : %s', self._path)

def wrap_compiler_type(compiler, compiler_type, folder_path: str):
    """
    a decorator to wrap compiler functions with DebugCompilerContext
    1. create DebugCompilerContext  
    2. set the context to thread local storage
    3. execute the compiler function within the context
    """
    def wrapped(*args, **kwargs):
        with DebugCompilerContext(compiler_type, folder_path) as ctx:
            compiler_status.ctx = ctx
            return compiler(*args, **kwargs)
    return wrapped

@contextmanager
def autotune_dump(graph, mode_value):
    """
    A context manager to dump concrete graph before and after optimize_graph_without_runtime execution
    """
    if mode_value == "max-autotune":
        compiler_status.ctx.dump_ge_graph(graph, "ge_graph")
    yield
    if mode_value == "max-autotune":
        compiler_status.ctx.dump_ge_graph(graph, "after_allpass")

def pass_execution_ge(pass_func, *args, **kwargs):
    """
    executing Pass functions and saving the concrete graph after execution
    """
    graph = args[0]
    if not isinstance(graph, GeGraph):
        raise TypeError(
            f"Expected GeGraph, got {type(graph).__name__}"
        )
    result = pass_func(*args, **kwargs)
    if os.getenv("TORCH_COMPILE_DEBUG") == "1":
        pass_name = pass_func.__name__ if pass_func is not None else ""
        compiler_status.ctx.dump_ge_graph(graph, f"after_{pass_name}")
    return result

def pass_execution_fx(pass_func, *args, **kwargs):
    """
    executing Pass functions and saving the concrete graph after execution
    """
    gm = args[0]
    if not isinstance(gm, GraphModule):
        raise TypeError(
            f"Expected fx.GraphModule, got {type(gm).__name__}"
        )
    result = pass_func(*args, **kwargs)
    if os.getenv("TORCH_COMPILE_DEBUG") == "1":
        pass_name = pass_func.__name__ if pass_func is not None else ""
        compiler_status.ctx.dump_fx_graph(gm, f"after_{pass_name}")
    return result

class DebugPassContext:
    """
    A debugging context manager class used to track and debug concrete computation graphs 
    when executing Pass functions.

    Usage:
    with DebugPassContext(concrete_graph, pass_name):
        pass_func()  # Execute the Pass function within this context; debugging logic triggers on exit
    """
    def __init__(self, graph, pass_name):
        self.graph = graph
        self.pass_name = pass_name

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if os.getenv("TORCH_COMPILE_DEBUG") == "1":
            compiler_status.ctx.dump_ge_graph(self.graph, self.pass_name)

# class CompilerContext():

#     """
#     A context manager class for creating and managing debug directories during compiler execution 
#     """
#     _counter = 0

#     def create_debug_dir(folder_name: str) -> Optional[str]:
#         debug_dir =  get_debug_dir()
#         dir_path = os.path.join(
#             debug_dir,
#             "torchair",
#             f"{folder_name}",
#         )
#         if not os.path.exists(dir_path):
#             os.makedirs(dir_path, exist_ok=True)
#         return dir_path

#     def __init__(self, compiler_type, aot_graph_name) -> None:
#         self._compiler_type = compiler_type
#         self._aot_graph_name = aot_graph_name
#         self._path = None

#     def __enter__(self) -> None:
#         self._path = self.create_debug_dir(f"{self._aot_graph_name}/{self._compiler_type}")
#         return self

#     def __exit__(self, exc_type, exc_val, exc_tb) -> None:
#         logger.debug('DebugCompilerContext save success to : %s', self._path)


# def fx_save(gm,file_name):
#     file_name = f"{self._counter:03d}_aot_{self._compiler_type}_{file_name}.txt"
#     os.makedirs(self._path, exist_ok=True)
#     graph_str = gm.print_readable(  
#         print_output=False,    
#         include_stride=True,  
#         include_device=True  
#     )  
    
#     with open(os.path.join(self._path , file_name), "w", encoding="utf-8") as f:  
#         f.write(graph_str)  
#     self._counter += 1
        

# def dump_file(concrete_graph ,file_name):
    
#     output_file_path = self._path
#     os.makedirs(output_file_path, exist_ok=True)
#     file_name = f"{self._counter:03d}_aot_{self._compiler_type}_{file_name}.pbtxt"
#     concrete_graph.dump(os.path.join(output_file_path, file_name))
#     self._counter += 1