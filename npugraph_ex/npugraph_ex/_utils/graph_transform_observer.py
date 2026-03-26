import os
import threading
from typing import Callable

from torch._dynamo.utils import get_debug_dir
from torch.fx.graph_module import GraphModule

from npugraph_ex._utils.path_manager import PathManager
from npugraph_ex.core.utils import logger

debug_ctx = threading.local()


class GraphTransformObserver:
    """
    Custom FX Pass observer to print debug information before and after FX Pass execution.
    """
    __file_count = 0

    def __init__(self, gm: GraphModule, example_inputs, config) -> None:
        self.gm = gm
        self.example_inputs = example_inputs
        self.config = config
        self._phase = getattr(debug_ctx, 'phase', 'default')
        self._path = os.path.join(DebugContext.current_path(), f"{self._phase}")
        self._dump_enabled = os.getenv("TORCH_COMPILE_DEBUG", "0") == "1"
        self._logger = logger
       
    @classmethod
    def get_current_file_count(cls):
        return cls.__file_count

    @classmethod
    def reset_file_count(cls):
        cls.__file_count = 0

    def apply_gm_pass(self, pass_fn: Callable, pass_name: str, enable_log=False):
        if enable_log:
            self._logger.debug('[%s] before [%s] execution, graph is %s', self._phase, pass_name, self.gm.graph)

        res = pass_fn(self.gm, self.example_inputs, self.config)

        if enable_log:
            self._logger.debug('[%s] after [%s] execution, graph is %s', self._phase, pass_name, self.gm.graph)

        if not self._dump_enabled:
            return res
        self.dump_gm(self.gm, "graph_after_" + pass_name)
        return res


    def dump_gm(self, gm: GraphModule, file_name: str):
        """
        Non-pass function that requires sequential invocation with an ordinal number.
        """
        if not self._dump_enabled:
            return
        dump_fx_safety(gm, os.path.join(
            self._path, f"{GraphTransformObserver.__file_count:03d}_aot_{self._phase}_{file_name}.txt"))
        GraphTransformObserver.__file_count += 1
        return


class DebugContext():
    """
    Debug context manager. Tracks debug phase and generates unique model debug paths.
    """
    COUNT = -1

    def __init__(self, phase: str, custom_path: str = None) -> None:
        debug_ctx.phase = phase
        debug_ctx.custom_path = custom_path
        self.enabled = os.getenv("TORCH_COMPILE_DEBUG", "0") == "1"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        GraphTransformObserver.reset_file_count()
        # 自动清除 custom_path，避免影响后续调用
        debug_ctx.custom_path = None
        if self.enabled:
            logger.debug(
                "[%s] Full debug info saved to: %s",
                getattr(debug_ctx, 'phase', 'default'),
                self.current_path()
            )
        if exc_type is None:
            return True
        else:
            raise exc_val.with_traceback(exc_tb)

    @classmethod
    def current_path(cls) -> str:
        phase = getattr(debug_ctx, 'phase', 'default')
        custom_path = getattr(debug_ctx, 'custom_path', None)

        if phase == "compile_fx":
            # 自定义路径模式
            if custom_path:
                # 获取 get_debug_dir() 最后两级目录名
                debug_dir = get_debug_dir()
                parent_dir = os.path.basename(os.path.dirname(debug_dir))
                current_dir = os.path.basename(debug_dir)
                debug_dir_name = os.path.join(parent_dir, current_dir)
                return os.path.join(custom_path, debug_dir_name, "npugraph_ex")
            # compile_fx 模式：去掉 model_id 层级
            return os.path.join(get_debug_dir(), "npugraph_ex")

        # 默认模式：保留 model_id 层级
        return os.path.join(get_debug_dir(), "npugraph_ex", f"model__{cls.COUNT}")
    
    @classmethod
    def next_path(cls) -> str:
        cls.COUNT += 1
        return cls.current_path()


def get_phase_path():
    return os.path.join(DebugContext.current_path(), getattr(debug_ctx, 'phase', 'default'))
    

def wrap_compiler_phase(compiler: Callable, phase: str, custom_path: str = None) -> Callable:
    """
    Wrap a compiler function with a debug context for the specified phase.
    """
    if phase == "inference":
        phase = "forward"

    def wrapped(*args, **kwargs):
        with DebugContext(phase, custom_path=custom_path):
            return compiler(*args, **kwargs)
    return wrapped


def wrap_debug_compilers(
    fw_compiler: Callable,
    backward_compiler: Callable,
    inference_compiler: Callable,
    joint_compiler: Callable
):
    """
    Wrap compilers with debug context to enable FX graph dumping.
    """
    fw_compiler = wrap_compiler_phase(fw_compiler, "forward")
    backward_compiler = wrap_compiler_phase(backward_compiler, "backward")
    inference_compiler = wrap_compiler_phase(inference_compiler, "forward")
    joint_compiler = wrap_compiler_phase(joint_compiler, "joint")
    
    return fw_compiler, backward_compiler, inference_compiler, joint_compiler


def dump_fx_safety(gm, file_path: str = None):
    """
    Save the FX graph txt.
    """
    if file_path is None:
        logger.warning("dump file_path is None, skip dump graph.")
        return
    PathManager.check_path_writeable_and_safety(file_path)

    graph_str = gm.print_readable(False)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(graph_str)