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
from typing import Union
from torchair._utils.path_manager import PathManager
from functools import partial


class GraphTransformObserver:
    '''
    Custom FX Pass observer to print debug information before and after FX Pass execution.
    '''
    def __init__(self, folder_path: str, phase: str) -> None:
        self._counter = 0
        self._phase = phase
        self._path = os.path.join(folder_path, f"{self._phase}")

    def __enter__(self):
        PathManager.check_path_writeable_and_safety(self._path)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            return True
        else:
            raise exc_val.with_traceback(exc_tb)

    def apply_gm_pass_and_save(self, pass_fn, gm: GraphModule, example_inputs, config, msg: str):
        """
        The Custom FX Pass input parameter is :
        pass_fn(gm):
        wrapped_recover = partial(
        lambda fn, gm, *args: fn(gm),  # 匿名函数忽略多余的 args（即 example_inputs）
        recover_view_inplace_pattern  # 第一个参数固定为原函数
    )
        """
        pass_fn(gm, example_inputs, config)
        dump_fx_safety(gm, f"{self._counter:03d}_aot_{self._phase}_{msg}.txt", self._path)
        return 

    def apply_gegraph_pass_and_save(self, pass_fn, graph: GeGraph, example_inputs, config, msg: str):
        """
        The Custom FX Pass input parameter is :
            apply_gegraph_pass(self, pass_fn, example_inputs, config):
        """
        res = pass_fn(graph, example_inputs, config)
        file_name = f"{self._counter:03d}_aot_{self._phase}_{msg}.pbtxt"
        dump_graph(os.path.join(self._path, file_name), graph)
        return res

def wrap_compiler_type(compiler, folder_path: str, phase: str):
    """
    a decorator to wrap compiler functions with DebugCompilerContext
    """
    def wrapped(*args, **kwargs):
        with GraphTransformObserver(folder_path, phase) as observer:
            wrapped_compiler = partial(compiler, *args, **kwargs, observer=observer)
            return wrapped_compiler()
    return wrapped


def dump_fx_safety(gm, file_name, folder_path: str = None, check_exists: bool = False):
    """
    Save the FX graph.
    """
    if not isinstance(check_exists, bool):
        raise TypeError(
            f"check_exists must be a bool, got {type(check_exists).__name__}"
        )
    if check_exists:
        PathManager.check_path_writeable_and_safety(folder_path)
    graph_str = gm.print_readable(
        print_output=False,
        include_stride=True,
        include_device=True
    )
    with open(os.path.join(folder_path, file_name), "w", encoding="utf-8") as f:
        f.write(graph_str)
