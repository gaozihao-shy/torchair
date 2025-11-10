import os
import copy
from torch._dynamo.utils import get_debug_dir
import threading
from torchair.core.utils import logger 
from torch.fx.graph_module import GraphModule
from torchair._ge_concrete_graph.utils import dump_graph
from torchair.ge._ge_graph import GeGraph
from typing import  Callable
from functools import partial
import itertools

debug_ctx = threading.local()
debug_ctx.phase = "default"

class DebugContext():
    """
    Generate a model name from the GraphModule.
    """
    COUNT = -1

    def __init__(self, phase: str) -> None:
        debug_ctx.phase = phase
    
    @classmethod
    def current_path(cls) -> str:
        return os.path.join(get_debug_dir(), "torchair", f"model_{cls.COUNT:03d}")
    
    @classmethod
    def next_path(cls) -> str:
        cls.COUNT += 1
        return cls.current_path()
    
class GraphObserver:
    '''
    Custom FX Pass observer to print debug information before and after FX Pass execution.
    '''
    __pass_count = 0
    
    def __init__(self, gm: GraphModule = None, example_inputs=None, config=None) -> None:
        self._phase = debug_ctx.phase
        self._path = os.path.join(DebugContext.current_path(), f"{self._phase}")
        self.gm = gm
        self.example_inputs = example_inputs
        self.config = config
        self.dump_enabled = os.getenv("TORCHAIR_COMPILE_DEBUG") == "1"

    def apply_gm_pass(self, pass_fn, msg: str):
        res = pass_fn(self.gm, self.example_inputs, self.config)
        if not self.dump_enabled:
            return res
        self.dump_gm(self.gm, msg)
        return res


    def apply_gegraph_pass(self, pass_fn, ge: GeGraph, msg: str):
        """
        The Custom FX Pass input parameter is :
            apply_gegraph_pass(self, pass_fn, example_inputs, config):
        """
        res = pass_fn(ge)
        if not self.dump_enabled:
            return res
        os.makedirs(self._path, exist_ok=True)
        file_name = f"{GraphObserver.__pass_count:03d}_aot_{self._phase}_{msg}.pbtxt"
        dump_graph(os.path.join(self._path, file_name), ge)
        GraphObserver.__pass_count += 1
        return res
    

    def dump_gm(self, gm: GraphModule, msg: str):
        """
        非pass函数且需要序号调用
        """
        if not self.dump_enabled:
            return
        dump_fx_safety(gm, os.path.join(
            self._path, f"{GraphObserver.__pass_count:03d}_aot_{self._phase}_{msg}.txt"))
        GraphObserver.__pass_count += 1
        return


def wrap_debug_compilers(
    fw_compiler: Callable,
    backward_compiler: Callable,
    inference_compiler: Callable,
    joint_compiler: Callable
):

    def wrap_compiler_phase(compiler: Callable, phase: str) -> Callable:
        def wrapped(*args, **kwargs):
            DebugContext(phase)
            return compiler(*args, **kwargs)
        return wrapped

    fw_compiler = wrap_compiler_phase(fw_compiler, "forward")
    backward_compiler = wrap_compiler_phase(backward_compiler, "backward")
    inference_compiler = wrap_compiler_phase(inference_compiler, "inference")
    joint_compiler = wrap_compiler_phase(joint_compiler, "joint")
    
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
