import functools
import inspect
import torch
from typing import Callable, get_origin, get_args, List

from torchair._ast.utils import torch_type_to_ast_type


def _c_wraps(v, typ):
    from torchair._ast.tensor import _Tensor
    if typ is _Tensor:
        return v.handle
    if typ is List and all(isinstance(item, _Tensor) for item in v):
        return [item.handle for item in v]
    if typ is torch.dtype:
        return torch_type_to_ast_type(v)
    return v
    # raise ValueError(f"Unsupported type {typ} value {repr(v)} for c argument")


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
            from torchair._ast.tensor import _Tensor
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

def jit(fn):
    from torchair._ast.core import _TileGraph
    from torchair._ast.ops import load, load_list
    def load_args(*args):
        ast_arg_list = []
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                ast_arg_list.append(load(i, arg))
            elif isinstance(arg, List) and all(isinstance(item, torch.Tensor) for item in arg):
                ast_arg_list.append(load_list(i, arg))
        return ast_arg_list


    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _TileGraph() as graph:
            # ast_args = [load(i, arg) for i, arg in enumerate(args) if isinstance(arg, torch.Tensor)]
            ast_args = load_args(*args)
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
        from torchair._ast.ops import set_vec_tile_shapes, store
        set_vec_tile_shapes(_default_vec_tile_shapes)
        _outputs = func(*args, **kwargs)
        store(first_arg, _outputs)
        return first_arg

    return wrap_func_with_output
