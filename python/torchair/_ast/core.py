import atexit
import logging
import threading
import ctypes
from typing import List
import torch

from torchair._ast.tensor import _Tensor
from torchair._ast.utils import torch_type_to_ast_type, ast_type_to_torch_type

from torchair.core import _torchast as c_lib

threadlocal = threading.local()
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class _ClibAst:

    @classmethod
    def create_context(cls):
        return cls.emit('CreateContext')

    @classmethod
    def destroy_context(cls, ctx):
        cls.emit('DestroyContext', ctx)

    @classmethod
    def emit(cls, op, *args):
        logger.info(f'emit op :{op}')
        c_func = getattr(c_lib, op, None)
        if c_func is None:
            raise AttributeError(f"C api {op} not found in libast")
        return c_func(*args)


class _VirtualAst:
    '''
    This class is a virtual ctx for manage threadlocal ast context
    '''

    def __getattr__(self, name):
        def snake_to_camel(name):
            return ''.join([word.capitalize() for word in name.split('_')])

        logger.info(f'name: {name}, self.tile_graph.ctx:{self.tile_graph.ctx}')
        setattr(self, name, lambda *args: self.tile_graph.call(snake_to_camel(name), *args))
        return getattr(self, name)

    @property
    def tile_graph(self):
        return getattr(threadlocal, "ast_tile_graph", _NullTileGraph())

    @tile_graph.setter
    def tile_graph(self, value):
        setattr(threadlocal, "ast_tile_graph", value)

    def swap_tile_graph(self, tile_graph):
        logger.info(f'swap_tile_graph')
        prior = self.tile_graph
        self.tile_graph = tile_graph
        return prior


ast = _VirtualAst()


class _TileGraph:
    def __init__(self):
        self.prior = None
        self.ctx = None

    def __enter__(self):
        logger.info("_TileGraph.__enter__")
        self.prior = ast.swap_tile_graph(self)
        self.ctx = _ClibAst.create_context()
        return self

    def __exit__(self, *args):
        ast.swap_tile_graph(self.prior)
        _ClibAst.destroy_context(self.ctx)
        self.ctx = None

    def get_tensor_dtype_and_dims(self, tensor: '_Tensor'):
        if self.ctx is None:
            raise RuntimeError("No tile graph in context")
        dtype = _ClibAst.emit('GetTensorDtype', self.ctx, tensor.handle)
        c_int64_array = _ClibAst.emit('GetTensorDims', self.ctx, tensor.handle)
        return ast_type_to_torch_type(dtype), c_int64_array

    def call(self, op, *c_args):
        if self.ctx is None:
            raise RuntimeError("No tile graph in context")
        logger.info(f'_TileGraph.call.context:{self.ctx}')
        return _Tensor(self, _ClibAst.emit(op, self.ctx, *c_args))

    def begin_function(self):
        logger.info(f'beginFunction run :{self.ctx}')
        _ClibAst.emit("BeginFunction", self.ctx)

    def end_function(self):
        logger.info(f'endFunction run :{self.ctx}')
        _ClibAst.emit("EndFunction", self.ctx)

    def run(self, *args):
        def flatten(lst):
            for item in lst:
                if isinstance(item, list):
                    yield from flatten(item)
                else:
                    yield item

        logger.info(f'start run :{self.ctx}')
        if torch.npu.is_available():
            _ClibAst.emit("Compile", self.ctx)
            stream = torch.npu.current_stream().npu_stream
            # stream类型是PyLong，需要转c_void_ptr
            logger.info(f'stream: {stream} stream_ptr: {id(stream)}, c_ptr: {ctypes.cast(id(stream), ctypes.c_void_p)}')
            work_space_size = _ClibAst.emit("GetWorkspaceSize", self.ctx)
            workspace = torch.empty([work_space_size], dtype=torch.int8, device='npu')
            args = list(flatten(args))
            args = [arg.data_ptr() for arg in args]
            _ClibAst.emit("Run", self.ctx, workspace.data_ptr(), stream, args)
        else:
            raise RuntimeError("NPU is not available.")


class _NullTileGraph(_TileGraph):
    def emit(self, op, *args, **kwargs):
        raise RuntimeError("No tile graph set")


def astInit(soc_veriosn=""):
    return _ClibAst.emit("Init", soc_veriosn)


def finalize():
    return _ClibAst.emit("AstFinalize")

_init_flag = False

def _initialize():
    global _init_flag
    if _init_flag is False:
        logger.info("Module is being initialized...")
        # 初始化资源
        astInit()
        _init_flag = True
        logger.info("Module initialized with _TileGraph...")

def _cleanup():
    global _init_flag
    logger.info("Module is being cleaned up...")
    # 释放资源
    if _init_flag is True:
        finalize()
        _init_flag = False


# 注册清理函数
atexit.register(_cleanup)

# 确保只初始化一次
_initialize()
