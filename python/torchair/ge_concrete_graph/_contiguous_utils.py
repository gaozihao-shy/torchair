import contextlib
import copy
from pickle import TRUE
import sympy

import torch
from torch._dynamo.utils import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor
from torchair.core.concrete_graph import ValuePack
from torchair.configs.compiler_config import CompilerConfig
from torchair.ge_concrete_graph.ge_graph import is_sym, Tensor
from python.torchair.ge_concrete_graph._contiguous import gen_contiguous_storagesize, gen_contiguous_stride, contiguous

view_white_list = {'aten.permute.default': 0, 'aten.view.default': 0, 'aten.transpose.int': 0, 'aten.t.default': 0,
                   'aten.slice.Tensor': 0}


def is_sym_node(meta_dim, arg):
    if hasattr(arg, "Mapsym"):
        mapsym = getattr(arg, "Mapsym")
        for sym in mapsym.keys():
            if meta_dim == sym:
                return True
    else:
        arg_shape = getattr(arg, "Srcshape") if hasattr(arg, "Srcshape") else arg.symsize
        for dim_val in arg_shape:
            if is_sym(dim_val) and dim_val == meta_dim:
                return True
    return False


def set_ge_outputs(ge_outputs, meta_outputs):
    if isinstance(ge_outputs, Tensor):
        ge_outputs.set_meta(meta_outputs)
    elif isinstance(ge_outputs, int):
        if not isinstance(meta_outputs, (torch.SymInt, int)):
            raise AssertionError("meta_outputs must be a torch.SymInt or an integer.")
    else:
        if not isinstance(ge_outputs, (list, tuple)):
            raise AssertionError
        if not isinstance(meta_outputs, (list, tuple)):
            raise AssertionError
        if len(ge_outputs) != len(meta_outputs):
            raise AssertionError
        for meta_output, ge_output in zip(meta_outputs, ge_outputs):
            if meta_output is None:
                continue
            set_ge_outputs(ge_output, meta_output)


#构造连续的meta输入，用于反推的meta信息传递
def set_meta_tensor_info(arg):
    view_shape = arg.symsize
    view_stride = gen_contiguous_stride(view_shape)
    view_storagesize = gen_contiguous_storagesize(view_shape)
    meta_empty = torch.empty(view_storagesize, device=arg.meta.device, dtype=arg.meta.dtype)
    args_meta = meta_empty.as_strided(view_shape, view_stride, 0)
        
    return args_meta


#对于slice，不支持start，end及stride为动态的场景
#对于rehsape，不支持目标shape为无法获取的动态shape场景
def is_view_case(target, args, meta_outputs):
    is_view_support = False
    if str(target) == 'aten.slice.Tensor':
        if is_sym(args[0].symsize[args[1]]):
            return False
    if str(target) in view_white_list:
        input_tensor_index = view_white_list.get(str(target))
        is_view_support = True
        for meta_dim in meta_outputs.size():
            if is_sym(meta_dim):
                is_view_support = is_sym_node(meta_dim, args[input_tensor_index])
    return is_view_support  


def _get_npu_outputs_of_view_ops(target, args, kwargs, meta_outputs):
    input_tensor_index = view_white_list.get(str(target))
    if input_tensor_index is None:
        raise AssertionError("Unsupported case for contiguous.")

    if not hasattr(args[input_tensor_index], "Fake"):
        meta_con = set_meta_tensor_info(args[input_tensor_index])
        setattr(args[input_tensor_index], "Srcshape", args[input_tensor_index].symsize)
        setattr(args[input_tensor_index], "Fake", meta_con)
        setattr(args[input_tensor_index], "Mapsym", {})

    if target is "aten.view.default" and hasattr(args[input_tensor_index], "Mapsym"):
        if isinstance(args[1], Tensor):
            mapsym = getattr(args[input_tensor_index], "Mapsym")
            for idx, sym in enumerate(args[1].meta):
                if is_sym(sym):
                    mapsym[sym] = args[1].node.input[idx]
            setattr(args[input_tensor_index], "Mapsym", mapsym)

    args_meta = [None] * len(args)
    kwargs_meta = {}
    for idx, arg in enumerate(args):
        if hasattr(arg, "Fake"):
            args_meta[idx] = getattr(arg, "Fake")
        elif isinstance(arg, Tensor):
            args_meta[idx] = arg.meta
        else:
            args_meta[idx] = arg

    for key, value in kwargs.items():
        if hasattr(value, "Fake"):
            kwargs_meta[key] = getattr(value, "Fake")
        elif isinstance(value, Tensor):
            kwargs_meta[key] = value.meta
        else:
            kwargs_meta[key] = value

    fake_mode = detect_fake_mode(None)
    with fake_mode:
        meta_outputs_con = target(*args_meta, **kwargs_meta)

    if isinstance(meta_outputs_con, (tuple, list)):
        view_npu_outputs = [copy.copy(args[input_tensor_index]) for _ in range(len(meta_outputs))]
        for idx, npu_output in enumerate(view_npu_outputs):
            setattr(npu_output, "Fake", meta_outputs_con[idx])
            setattr(npu_output, "Srcshape", getattr(args[input_tensor_index], "Srcshape"))
    elif isinstance(meta_outputs_con, FakeTensor):
        view_npu_outputs = copy.copy(args[input_tensor_index])
        setattr(view_npu_outputs, "Fake", meta_outputs_con)
        setattr(view_npu_outputs, "Srcshape", getattr(args[input_tensor_index], "Srcshape"))
    else:
        raise AssertionError("Other output types are not supported for view ops, except for tensor and tensor list.")
    
    set_ge_outputs(view_npu_outputs, meta_outputs)
    return view_npu_outputs


def con_view_output(graph, args):
    args_new = []
    for arg in args:
        is_view2output_flag = False
        arg = arg.npu if isinstance(arg, ValuePack) else arg
        if not isinstance(arg, Tensor) or is_sym(arg):
            args_new.append(arg)
            continue
        for _, fx_input_meta in graph._all_meta_tensor_input.items():
            if torch._C._is_alias_of(fx_input_meta, arg.meta):
                args_new.append(arg)
                is_view2output_flag = True
                break
        if is_view2output_flag:
            continue
        args_new.append(contiguous(arg, graph.inputs))
    return args_new

        
def _guard_view_input(func):
    def wrapper(*args, **kwargs):
        if is_view_optimize:
        #判断经过的target是可跳过的view类操作，则刷新反推的meta信息
        #若为不可跳过的view类操作或计算类节点，则对参数做反推的推导
            if is_view_case(args[1], args[2], args[4], args[0].graph):
                ge_outputs = _get_npu_outputs_of_view_ops(args[1], args[2], args[3], args[4])
                return ge_outputs
            elif args[1] == "output":
                args_new = con_view_output(args[0], args[2][0])
                args = (args[0], args[1], [args_new], args[3], args[4])                          
            else:
                args_new = [contiguous(arg, args[0].graph) for arg in args[2]]
                kwargs_new = {key: contiguous(val, args[0].graph) for key, val in args[3].items()}
                args = (args[0], args[1], args_new, kwargs_new, args[4])
        return func(*args, **kwargs)

    return wrapper


def is_view_optimize(compiler_config: CompilerConfig):
    return compiler_config.experimental_config.enable_view_optimize
