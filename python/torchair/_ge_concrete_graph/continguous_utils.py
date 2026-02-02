import copy

from typing import Any, Dict, List, Tuple, Union, Callable

import torch
from torch.fx.node import Argument, Target
from torch._dynamo.utils import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from torchair.core.utils import logger
from torchair.ge._ge_graph import is_sym, Tensor
from torchair._ge_concrete_graph.continguous import gen_contiguous_storagesize, gen_contiguous_stride, optimize_view
from torchair.scope._scope_attr import has_scope_attr, get_scope_level

import threading
_view_scope_local = threading.local()

view_white_list = {'aten.permute.default': 0, 'aten.view.default': 0, 'aten.transpose.int': 0, 'aten.t.default': 0, 
                   'aten.reshape.default': 0}


def _check_scope_boundary_crossed():
    """
    检查scope级别是否发生变化（跨越了scope边界）。
    当从scope外进入scope内，或从scope内退出到scope外时，返回True。
    用于在scope边界强制触发view反推，实现scope内外独立的view优化。
    """
    current_level = get_scope_level()
    if not hasattr(_view_scope_local, 'last_scope_level'):
        _view_scope_local.last_scope_level = 0
    
    last_level = _view_scope_local.last_scope_level
    _view_scope_local.last_scope_level = current_level
    
    return last_level != current_level


def reset_view_scope_tracking():
    """重置scope级别跟踪，用于新的编译会话开始时调用"""
    _view_scope_local.last_scope_level = 0


class ViewFakeTensor:
    def __init__(self, meta, srcshape):
        self._meta = meta
        self._srcshape = srcshape
        self._mapsym = {}
    
    @property
    def meta(self):
        return self._meta

    @property
    def srcshape(self):
        return self._srcshape

    @property
    def mapsym(self):
        return self._mapsym
    
    def set_mapsym(self, mapsym):
        if not isinstance(mapsym, dict):
            raise AssertionError("mapsym must be a dict.")
        self._mapsym.update(mapsym)

    def set_meta(self, meta):
        self._meta = meta


def set_ge_outputs(ge_outputs, meta_outputs):
    if isinstance(ge_outputs, Tensor):
        ge_outputs.set_meta(meta_outputs)
    elif isinstance(ge_outputs, int):
        if not isinstance(meta_outputs, (torch.SymInt, int)):
            raise AssertionError("meta_outputs must be a torch.SymInt or an integer.")
    else:
        if not isinstance(ge_outputs, (list, tuple)):
            raise AssertionError("ge_outputs must be a list or a tuple.")
        if not isinstance(meta_outputs, (list, tuple)):
            raise AssertionError("meta_outputs must be a list or a tuple.")
        if len(ge_outputs) != len(meta_outputs):
            raise AssertionError("The length of ge_outputs must be equal to meta_outputs.")
        for meta_output, ge_output in zip(meta_outputs, ge_outputs):
            if meta_output is None:
                continue
            set_ge_outputs(ge_output, meta_output)


def set_meta_tensor_info(arg):
    view_shape = arg.symsize
    view_stride = gen_contiguous_stride(view_shape)
    if list(arg.meta.stride()) != view_stride:
        args_meta = arg.meta.as_strided(view_shape, view_stride, 0)
    else:
        args_meta = arg.meta
        
    return args_meta


def set_fake_mapsym(view_list, fake):
    mapsym = {}
    if isinstance(view_list, Tensor):
        for idx, sym in enumerate(view_list.meta):
            if is_sym(sym):
                mapsym[str(sym)] = view_list.node.input[idx]
        fake.set_mapsym(mapsym)


def is_view_case(target, args, meta_outputs):
    if str(target) in view_white_list:
        input_tensor_index = view_white_list.get(str(target))
        if input_tensor_index is None:
            raise AssertionError("Unsupported case for contiguous.")

        if not hasattr(args[input_tensor_index], "view_faketensor"):
            meta_con = set_meta_tensor_info(args[input_tensor_index])
            fake = ViewFakeTensor(meta_con, args[input_tensor_index].symsize)
        else:
            fake = getattr(args[input_tensor_index], "view_faketensor")

        if str(target) == "aten.view.default" or str(target) == 'aten.reshape.default':
            set_fake_mapsym(args[1], fake)
            if not all([(not is_sym(meta_dim) or str(meta_dim) in fake.mapsym.keys()) \
                for meta_dim in meta_outputs.size()]):
                return False
        setattr(args[input_tensor_index], "view_faketensor", fake)
        return True
    else:
        return False


def _get_npu_outputs_of_view_ops(target, args, kwargs, meta_outputs):
    input_tensor_index = view_white_list.get(str(target))
    args_meta = [None] * len(args)
    for idx, arg in enumerate(args):
        if hasattr(arg, "view_faketensor"):
            args_meta[idx] = getattr(arg, "view_faketensor").meta
        elif isinstance(arg, Tensor):
            args_meta[idx] = arg.meta
        else:
            args_meta[idx] = arg

    fake_mode = detect_fake_mode(None)
    with fake_mode:
        meta_outputs_contiguous = target(*args_meta, **kwargs)

    fake = copy.copy(getattr(args[input_tensor_index], "view_faketensor"))
    fake.set_meta(meta_outputs_contiguous)
    if isinstance(meta_outputs_contiguous, (tuple, list)):
        view_npu_outputs = [copy.copy(args[input_tensor_index]) for _ in range(len(meta_outputs))]
        for _, npu_output in enumerate(view_npu_outputs):
            setattr(npu_output, "view_faketensor", fake)
    elif isinstance(meta_outputs_contiguous, FakeTensor):
        view_npu_outputs = copy.copy(args[input_tensor_index])
        setattr(view_npu_outputs, "view_faketensor", fake)
    else:
        raise AssertionError("Other output types are not supported for view ops, except for tensor and tensor list.")
    
    set_ge_outputs(view_npu_outputs, meta_outputs)
    return view_npu_outputs


def guard_view_input(func):
    def wrapper(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        if not self.config.experimental_config.enable_view_optimize:
            return func(self, target, args, kwargs, meta_outputs)
        
        # 检测是否跨越了scope边界（从scope外进入scope内，或从scope内退出到scope外）
        # 在scope边界强制触发view反推，使得scope内外的view优化相互独立
        scope_boundary_crossed = _check_scope_boundary_crossed()
        
        if scope_boundary_crossed:
            # 在scope边界，强制对之前累积的view操作进行反推
            # 这确保了之前的view操作对应的GE算子生成在正确的scope级别内
            logger.debug(f"Scope boundary crossed, force view optimize for operator {str(target)}")
            args = tuple(optimize_view(arg, self.graph) for arg in args)
            kwargs = {key: optimize_view(val, self.graph) for key, val in kwargs.items()}
        
        # view优化逻辑：判断经过的target是可跳过的view类操作，则刷新反推的meta信息
        # 若为不可跳过的view类操作或计算类节点，则对参数做反推的推导
        if is_view_case(target, args, meta_outputs):
            logger.debug(f"Do view optimize, skip the operator {str(target)}")
            return _get_npu_outputs_of_view_ops(target, args, kwargs, meta_outputs)
        
        # 非view类操作，对参数进行view反推（如果尚未在边界处反推过）
        if not scope_boundary_crossed:
            args = tuple(optimize_view(arg, self.graph) for arg in args)
            kwargs = {key: optimize_view(val, self.graph) for key, val in kwargs.items()}
        
        return func(self, target, args, kwargs, meta_outputs)

    return wrapper