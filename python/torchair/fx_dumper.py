import contextlib
import functools
import inspect
import os
from collections import defaultdict
from typing import List, Callable, Any, Dict, Tuple, Union

import torch
from torch.fx import Interpreter
from torch.fx.graph_module import GraphModule
from torch.fx.node import Argument, Target
from torchair.core.utils import logger
from contextlib import contextmanager
from datetime import datetime
import numpy as np
import threading


def _timestamp():
    return datetime.now().strftime("%Y%m%d%H%M%S%f")


_dump_info = threading.local()


@contextmanager
def _dump_ctx(stack: str):
    try:
        _dump_info.stack = stack
        yield
    finally:
        _dump_info.stack = ''


def _as_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().numpy()
    try:
        return np.array(x)
    except:
        return np.array(f'{x}')


def trace_dump(f):
    @functools.wraps(f)
    def inner(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any]):
        if not str(target).startswith('aten'):
            logger.debug(f'Skip dump non aten target {target}')
            return f(self, target, args, kwargs)

        logger.debug(
            f'Dumping {target} called from {_dump_info.stack} to {self.step_path}')
        os.makedirs(self.step_path, exist_ok=True)

        timestamp = _timestamp()
        for i, arg in enumerate(args):
            if isinstance(arg, (list, tuple)) and len(arg) and isinstance(arg[0], torch.Tensor):
                for j, tensor in enumerate(arg):
                    fn = self.full_path(f'{target}.INPUT.{i}.{j}.{timestamp}')
                    np.save(fn, _as_numpy(tensor))
                continue
            fn = self.full_path(f'{target}.INPUT.{i}.{timestamp}')
            np.save(fn, _as_numpy(arg))

        result = f(self, target, args, kwargs)

        for i, tensor in enumerate(result if isinstance(result, (list, tuple)) else [result]):
            fn = self.full_path(f'{target}.OUTPUT.{i}.{timestamp}')
            np.save(fn, _as_numpy(tensor))
        return result

    return inner


class NpuFxDumper(Interpreter):
    """
    Interpreter for collect npu graph meta from fx graph, such as sym of output, input shape ranges, etc.
    TODO: Add doc here
    """

    def __init__(self, gm: GraphModule, config=None, name=None):
        super().__init__(gm)
        self._filter = config.filter if config else None
        self._config = config
        self._step = 0
        self._name = name if name else f'gm_{_timestamp()}_dump'

    def run(self, *args, **kwargs):
        self._step += 1
        return super().run(*args, **kwargs)

    def full_path(self, name):
        return self._config.full_path(
            f'{self.step_path}/{name}', with_timestap=False)

    @property
    def step_path(self):
        return os.path.join(self._name, os.path.dirname(self._config.full_path(f'{self._step}/')))

    def run_node(self, n):
        if self._filter and self._filter(n.target) is None:
            return super().run_node(n)

        fline = n.stack_trace.split(
            ' File ')[-1].replace('\n', '') if n.stack_trace else '<no stack>'
        target = self._filter(n.target) if self._filter else n.target
        if (str(n.target) != str(target)):
            n.target = target
            logger.debug(f'Change {n.target} to {target} at {fline}')

        with _dump_ctx(f'{fline}'):
            return super().run_node(n)

    @trace_dump
    def call_function(self, target: Target, args: Tuple[Argument, ...], kwargs: Dict[str, Any]) -> Any:
        return super().call_function(target, args=args, kwargs=kwargs)
