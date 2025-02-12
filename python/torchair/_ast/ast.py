import atexit
import ctypes
import functools
import inspect
import logging
import os
import threading
from ctypes import cdll, c_int64, c_void_p, c_bool, c_char_p
from typing import List, Tuple, Callable
from typing import get_origin, get_args

import torch
import torch_npu
from torchair._ast.ast_op_support_declaration import declare_supported
from torchair._ge_concrete_graph.supported_declaration import F32, Support

threadlocal = threading.local()
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataType:
    AST_FLOAT8 = b"AST2_FP8"  # fp8 type, 暂不支持
    AST_FLOAT16 = b"AST2_FP16"  # fp16 type
    AST_FLOAT32 = b"AST2_FP32"  # float32 type
    AST_BFLOAT16 = b"AST2_BF16"  # bf16 type
    AST_INT64 = b"AST2_INT64"  # int64 type
    AST_INT32 = b"AST2_INT32"  # int32 type
    AST_INT4 = b"AST2_INT4"  # int4 type, 暂不支持
    AST_INT8 = b"AST2_INT8"  # int8 type
    AST_INT16 = b"AST2_INT16"  # int16 type
    AST_UINT16 = b"AST2_UINT16"  # uint16 type
    AST_UINT8 = b"AST2_UINT4"  # uint8 type
    AST_UINT32 = b"AST2_UINT32"  # unsigned int32
    AST_UINT64 = b"AST2_UINT64"  # unsigned int64
    AST_HF8 = b"AST2_HF8"  # hf8, 暂不支持
    AST_HF4 = b"AST2_HF4"  # hf4, 暂不支持


def torch_type_to_ast_type(dtype, m=DataType):
    if dtype is None:
        return m.AST_FLOAT32
    if dtype == torch.float32 or dtype == torch.float:
        return m.AST_FLOAT32
    if dtype == torch.float16:
        return m.AST_FLOAT16
    if torch.bfloat16:
        return m.AST_BFLOAT16
    if dtype == torch.int64:
        return m.AST_INT64
    if dtype == torch.int32 or dtype == torch.int:
        return m.AST_INT32
    if dtype == torch.int8:
        return m.AST_INT8
    if dtype == torch.int16:
        return m.AST_INT16
    if dtype == torch.uint8:
        return m.AST_UINT8
    if dtype == torch.uint16:
        return m.AST_UINT16
    if dtype == torch.uint32:
        return m.AST_UINT32
    if dtype == torch.uint64:
        return m.AST_UINT64
    raise RuntimeError(f"Unsupported torch type {dtype} by ast")


class _Array:
    def __init__(self, t):
        logger.info(f'_Array.__init__ with t: {t}')
        self.t = t

    def __getitem__(self, size):
        logger.info(f'_Array.__getitem__ with size: {size}')
        return (self.t * size)()

    def __call__(self, array):
        logger.info(f'_Array.__call__ with array: {array}')
        return (self.t * len(array))(*array)


class _ClibAst:
    # c_lib = cdll.LoadLibrary(os.path.join(os.path.dirname(__file__), '../../lib/libast.so'))
    c_lib = cdll.LoadLibrary(os.path.join(os.path.dirname(__file__), '/home/w00445606/code/ast/lib/libast.so'))

    @classmethod
    def create_context(cls):
        return cls.emit('CreateContext')

    @classmethod
    def destroy_context(cls, ctx):
        cls.emit('DestroyContext', ctx)

    @classmethod
    def emit(cls, op, *args):
        logger.info(f'emit op :{op}')
        c_func = getattr(cls.c_lib, op, None)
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
        # init()
        return self

    def __exit__(self, *args):
        # finalize()
        ast.swap_tile_graph(self.prior)
        _ClibAst.destroy_context(self.ctx)
        self.ctx = None

    def get_tensor_dtype_and_dims(self, tensor: '_Tensor'):
        if self.ctx is None:
            raise RuntimeError("No tile graph in context")
        dtype = _ClibAst.emit('GetTensorDtype', self.ctx, tensor.handle)
        dim_num = _ClibAst.emit('GetTensorDimNum', self.ctx, tensor.handle)
        logger.info(f'tensor.handle: {tensor.handle}, dim_num: {dim_num}, dtype: {dtype}')
        c_int64_array = _Array(c_int64)[dim_num]
        _ClibAst.emit('GetTensorDims', self.ctx, tensor.handle, dim_num, c_int64_array)
        return dtype, list(c_int64_array)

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
        logger.info(f'start run :{self.ctx}')
        if torch.npu.is_available():
            _ClibAst.emit("Compile", self.ctx)
            stream = torch.npu.current_stream().npu_stream
            # stream类型是PyLong，需要转c_void_ptr
            logger.info(
                f'ast.py stream: {stream} stream_ptr: {id(stream)}, c_ptr: {ctypes.cast(id(stream), ctypes.c_void_p)}')
            work_space_size = _ClibAst.emit("GetWorkspaceSize", self.ctx)
            workspace = torch.empty([work_space_size], dtype=torch.int8, device='npu')

            args = [ctypes.cast(arg.data_ptr(), ctypes.c_void_p) for arg in args]
            args_array = _Array(c_void_p)(args)
            _ClibAst.emit("Run", self.ctx, ctypes.cast(workspace.data_ptr(), ctypes.c_void_p),
                          ctypes.cast(stream, ctypes.c_void_p), args_array, len(args_array))
        else:
            raise RuntimeError("NPU is not available.")


class _NullTileGraph(_TileGraph):
    def emit(self, op, *args, **kwargs):
        raise RuntimeError("No tile graph set")


def _c_wraps(v, typ):
    if typ in (List[int], Tuple[int]):
        return _Array(c_int64)(v)
    if typ is int:
        return c_int64(v)
    if typ is _Tensor:
        return v.handle
    if typ is torch.dtype:
        return c_char_p(torch_type_to_ast_type(v))
    if typ is bool:
        return c_bool(v)
    if typ is str:
        return c_char_p(v.encode())
    raise ValueError(f"Unsupported type {typ} value {repr(v)} for c argument")


def type_constriants(f=None, **specify):
    def is_instance_of_type(value, typ) -> bool:
        origin = get_origin(typ)
        if origin is None:
            return isinstance(value, typ)
        if origin in (list, tuple):
            return isinstance(value, (list, tuple)) and all(
                is_instance_of_type(item, get_args(typ)[0]) for item in value)
        return False

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = inspect.signature(func).bind(*args, **kwargs)
            bound.apply_defaults()
            c_args = []
            for name, value in bound.arguments.items():
                expect_type = specify.get(name, func.__annotations__.get(name, _Tensor))
                if not is_instance_of_type(value, expect_type):
                    raise TypeError(
                        f"Argument {name} of {func.__name__} must be {expect_type}, but got {type(value).__name__}")
                c_args.append(_c_wraps(value, expect_type))
            result = func(*c_args)
            expect_type = specify.get('return', func.__annotations__.get('return', _Tensor))
            expect_type = type(None) if expect_type is None else expect_type
            if not is_instance_of_type(result, expect_type):
                raise TypeError(
                    f"Return value of {func.__name__} must be {expect_type}, but got {type(result).__name__}")
            return result

        return wrapper

    if f is not None:
        try:
            return decorator(f)
        except TypeError as e:
            return None
    return decorator


class _Tensor:
    def __init__(self, graph, handle):
        self.graph: _TileGraph = graph
        self.handle = handle

        self._size = None
        self._dtype = None

    def __add__(self, other):
        return add(self, other)

    def __sub__(self, other):
        return sub(self, other)

    def __mul__(self, other):
        return mul(self, other)

    def __truediv__(self, other):
        return div(self, other)

    def __repr__(self):
        return f"Tensor(id={self.handle}, dtype={self.dtype}, shape={self.shape})"

    @property
    def shape(self):
        return self.size()

    @property
    def dtype(self):
        if self._dtype is None:
            self._dtype, self._size = self.graph.get_tensor_dtype_and_dims(self)
        return self._dtype

    def size(self):
        if self._size is None:
            self._dtype, self._size = self.graph.get_tensor_dtype_and_dims(self)
        return self._size


def load(index: int, t: torch.Tensor):
    return create_tensor(t.dtype, t.dim(), list(t.size()), f"tensor{index}")


@type_constriants
def create_tensor(dtype: torch.dtype, dim_num: int, dims: List[int], tensor_name: str):
    return ast.create_tensor(tensor_name, dtype, dim_num, dims)


@type_constriants
def store(output, value) -> None:
    ast.assign(output, value)


@type_constriants
def broadcast(x, size: List[int]):
    return ast.broadcast(x, size, len(size))


@type_constriants
def row_max_expand(x):
    return ast.row_max_expand(x)


@type_constriants
def row_max_single(x):
    return ast.row_max_single(x)


@type_constriants
def row_sum_single(x):
    return ast.row_sum_single(x)


@type_constriants
def row_sum_expand(x):
    return ast.row_sum_expand(x)


@type_constriants
def add(x, y):
    return ast.add(x, y)


@declare_supported(torch.ops.aten.sub.Tensor, [
    Support(F32(64, 64), F32(64, 64), F32(64, 64))
])
@type_constriants
def sub(x, y):
    return ast.sub(x, y)


@type_constriants
def expand(x, y: List[int]):
    return ast.expand(x, y, len(y))


@type_constriants
def div(x, y):
    return ast.div(x, y)


@type_constriants
def exp(x):
    return ast.exp(x)


@type_constriants
def mul(x, y):
    return ast.mul(x, y)


@type_constriants
def reduce_max_expand(x, y: List[int]):
    return ast.reduce_max_expand(x, y, len(y))


@type_constriants
def reduce_max(x, y: List[int]):
    return ast.reduce_max(x, y, len(y))


@type_constriants
def matmul(x, y):
    return ast.matmul(x, y)


@type_constriants
def reduce_sum_expand(x, y: List[int]):
    return ast.reduce_sum_expand(x, y, len(y))


@type_constriants
def reduce_sum(x, y: List[int]):
    return ast.reduce_sum(x, y, len(y))


@type_constriants
def a_matmul_bt(x, y):
    return ast.a_matmul_bt(x, y)


@type_constriants
def a_matmul_b(x, y):
    return ast.a_matmul_b(x, y)


@type_constriants
def a_batch_mul_b(x, y, is_transpose=False):
    return ast.a_matmul_b(x, y, is_transpose)


@type_constriants
def reshape(x, new_shape: List[int]):
    return ast.reshape(x, new_shape)


@type_constriants
def rms_norm(x):
    return ast.rms_norm(x)


@type_constriants
def transpose(x, dim: List[int]):
    return ast.transpose(x, dim)


@type_constriants
def q_pe_rope(x, dim: List[int]):
    return ast.q_pe_rope(x, dim)


@type_constriants
def k_pe_rope(x, dim: List[int]):
    return ast.k_pe_rope(x, dim)


@type_constriants
def concat(x, y, dim: int):
    return ast.concat(x, y, dim)


@type_constriants
def scatter_update(x, y, z, dim: int):
    return ast.scatter_update(x, y, z, dim)


@type_constriants
def unsqueeze(x, dim: int):
    return ast.unsqueeze(x, dim)


@type_constriants
def softmax(x):
    return ast.softmax(x)


@type_constriants
def mul_s(x, y):
    return ast.mul_s(x, y)


@type_constriants
def set_vec_tile_shapes(shape: List[int]):
    return ast.ast_set_vec_tile_shapes(shape, len(shape))


@type_constriants
def set_cube_tile_shapes(x: List[int], y: List[int], z: List[int]):
    return ast.ast_set_cube_tile_shapes(x, y, z)


@type_constriants
def apply_rotary_pos_emb(q, k, cos, sin, position_ids, qembed, kembed, unsqueeze_dim: int = 1,
                         rope_tile_shape_config: List[int] = None):
    return ast.apply_rotary_pos_emb(q, k, cos, sin, position_ids, qembed, kembed, unsqueeze_dim, rope_tile_shape_config)


@type_constriants
def cast(x, dtype: torch.dtype):
    return ast.cast(x, dtype)


@type_constriants
def reciprocal(x):
    return ast.reciprocal(x)


@type_constriants
def vector_max(x, y):
    return ast.vector_max(x, y)


@type_constriants
def view(x, shape: List[int], offset: List[int]):
    return ast.view(x, shape, len(shape), offset, len(offset))


@type_constriants
def ast_set_vec_tile_shapes(m: List[int], k: List[int], n: List[int]):
    if len(m) != 2 or len(k) != 2 or len(n) != 2:
        raise RuntimeError("vec tile shape must be 2-dim!!!")
    return ast.ast_set_vec_tile_shapes(m, k, n)


def init():
    return _ClibAst.emit("AstInit")


def finalize():
    return _ClibAst.emit("AstFinalize")


_init_flag = False


def _initialize():
    global _init_flag
    if _init_flag is False:
        logger.info("Module is being initialized...")
        # 初始化资源
        init()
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


def jit(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _TileGraph() as graph:
            ast_args = [load(i, arg) for i, arg in enumerate(args) if isinstance(arg, torch.Tensor)]
            graph.begin_function()
            fn(*ast_args, **kwargs)
            graph.end_function()
            graph.run(*args)

    return wrapper


def _wrap_func_with_output(func: Callable):
    """Wrap a load func after ast op, used in testcase"""
    _default_vec_tile_shapes = [64, 64]

    @functools.wraps(func)
    def wrap_func_with_output(first_arg, *args, **kwargs):
        set_vec_tile_shapes(_default_vec_tile_shapes)
        _outputs = func(*args, **kwargs)
        store(first_arg, _outputs)
        return first_arg

    return wrap_func_with_output
