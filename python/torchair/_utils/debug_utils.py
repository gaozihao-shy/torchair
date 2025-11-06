from contextlib import contextmanager
import os
import copy
from torch._dynamo.utils import get_debug_dir
from torch._functorch.aot_autograd import get_aot_graph_name, get_aot_compilation_context, AOT_COUNTER
import threading
compiler_status = threading.local()
from torchair.core.utils import logger 
from torch.fx.graph_module import GraphModule
from torchair._ge_concrete_graph.utils import dump_graph
from torchair.ge._ge_graph import GeGraph
from typing import Union
from functools import partial
import itertools

def cur_model_name(gm: GraphModule) -> str:
    """
    Generate a model name from the GraphModule.
    """
    cp = copy.deepcopy(AOT_COUNTER)
    folder_path =  os.path.join(get_debug_dir(), "torchair", f"model_{next(cp)}")
    return folder_path

class DebugContext():
    """
    Generate a model name from the GraphModule.
    """
    def __init__(self, folder_path: str, phase: str) -> None:
        self.folder_path = folder_path
        self.phase = phase

def get_phase(graph_being_compiled):
    phase = "other"
    if len(graph_being_compiled) > 0:
        parts = graph_being_compiled[0].rsplit('_', 1)[-1]
        if len(parts) >= 1:
            phase = parts
    return phase

class GraphObserver:
    '''
    Custom FX Pass observer to print debug information before and after FX Pass execution.
    '''
    _counter = 0
    def __init__(self, ctx: DebugContext, gm: GraphModule, example_inputs, config) -> None:

        graph_being_compiled, _, nth_graph = get_aot_compilation_context()
        self._phase = ctx.phase
        self._path = os.path.join(ctx.folder_path, f"{self._phase}_{nth_graph}")
        self.gm = gm
        self.example_inputs = example_inputs
        self.config = config

    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            return True
        else:
            raise exc_val.with_traceback(exc_tb)

    def apply_gm_pass_and_save(self, pass_fn, msg: str):
        res = pass_fn(self.gm, self.example_inputs, self.config)
        self.dump_gm(self.gm, msg)
        return res

    def apply_gegraph_pass_and_save(self, pass_fn, msg: str):
        """
        The Custom FX Pass input parameter is :
            apply_gegraph_pass(self, pass_fn, example_inputs, config):
        """
        res = pass_fn(self.graph, self.example_inputs, self.config)
        
        os.makedirs(self._path, exist_ok=True)
        file_name = f"{self._counter:03d}_aot_{self._phase}_{msg}.pbtxt"
        dump_graph(os.path.join(self._path, file_name), self.graph)
        self._counter += 1
        return res
    
    def dump_gm(self, gm: GraphModule, msg: str):
        """
        非pass函数且需要序号调用
        """
        dump_fx_safety(gm, os.path.join(self._path, f"{self._counter:03d}_aot_{self._phase}_{msg}.txt"))
        self._counter += 1
        return

def wrap_compiler_type(compiler, folder_path: str, phase: str):
    """
    a decorator to wrap compiler functions with DebugCompilerContext
    """
    def wrapped(*args, **kwargs):
        ctx = DebugContext(folder_path, phase)
        wrapped_compiler = partial(compiler, *args, **kwargs, ctx=ctx)
        return wrapped_compiler()
    return wrapped

def dump_fx_safety(gm, file_path: str = None):
    """
    Save the FX graph  txt.
    """
    dir_path = os.path.dirname(file_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path) 

    graph_str = gm.print_readable(
        print_output=False,
        include_stride=True,
        include_device=True
    )
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(graph_str)
