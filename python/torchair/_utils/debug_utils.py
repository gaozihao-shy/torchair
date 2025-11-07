from contextlib import contextmanager
import os
from torch._dynamo.utils import get_debug_dir
from torch._functorch.aot_autograd import get_aot_graph_name, get_aot_compilation_context
import threading

from torchair.core.utils import logger 
from torch.fx.graph_module import GraphModule
from torchair._ge_concrete_graph.utils import dump_graph
from torchair.ge._ge_graph import GeGraph
from typing import Any, Callable, Union
from functools import partial
import itertools

debug_ctx = threading.local()

class DebugContext():
    """
    Generate a model name from the GraphModule.
    """
    MODEL_ID = itertools.count()

    def __init__(self, folder_path: str, phase: str) -> None:
        debug_ctx.folder_path = folder_path
        debug_ctx.phase = phase

    @classmethod
    def cur_dump_path(cls) -> str:
        return os.path.join(get_debug_dir(), "torchair", f"model_{next(cls.MODEL_ID)}")

class GraphObserver:
    '''
    Custom FX Pass observer to print debug information before and after FX Pass execution.
    '''
    
    def __init__(self, gm: GraphModule, example_inputs, config) -> None:
        self._phase = debug_ctx.phase
        self._path = os.path.join(debug_ctx.folder_path, f"{self._phase}")
        self.gm = gm
        self.example_inputs = example_inputs
        self.config = config
        self._counter = 1

    def apply_gm_pass(self, pass_fn, msg: str):
        res = pass_fn(self.gm, self.example_inputs, self.config)
        self.dump_gm(self.gm, msg)
        return res

    def apply_gegraph_pass(self, pass_fn, ge: GeGraph, msg: str):
        """
        The Custom FX Pass input parameter is :
            apply_gegraph_pass(self, pass_fn, example_inputs, config):
        """
        res = pass_fn(ge)
        
        os.makedirs(self._path, exist_ok=True)
        file_name = f"{self._counter:03d}_aot_{self._phase}_{msg}.pbtxt"
        dump_graph(os.path.join(self._path, file_name), ge)
        self._counter += 1
        return res
    

    def dump_gm(self, gm: GraphModule, msg: str):
        """
        非pass函数且需要序号调用
        """
        dump_fx_safety(gm, os.path.join(self._path, f"{self._counter:03d}_aot_{self._phase}_{msg}.txt"))
        self._counter += 1
        return


def wrap_debug_compilers(
    folder_path: str,
    fw_compiler: Callable,
    backward_compiler: Callable,
    inference_compiler: Callable,
    joint_compiler: Callable
):

    def wrap_compiler_phase(compiler: Callable, phase: str, folder_path: str) -> Callable:
        def wrapped(*args, **kwargs):
            with DebugContext(phase, folder_path) as ctx:
                return compiler(*args, **kwargs)
        return wrapped

    fw_compiler = wrap_compiler_phase(fw_compiler, "forward", folder_path)
    backward_compiler = wrap_compiler_phase(backward_compiler, "backward", folder_path)
    inference_compiler = wrap_compiler_phase(inference_compiler, "inference", folder_path)
    joint_compiler = wrap_compiler_phase(joint_compiler, "joint", folder_path)
    
    return fw_compiler, backward_compiler, inference_compiler, joint_compiler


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
