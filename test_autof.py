#!/usr/bin/python3
# -*- coding: utf-8 -*-
# from libs.tools import *
import torch
import torch.nn as nn
import torch_npu

import logging

import os

import torchair
from torchair._ge_concrete_graph import ge_apis as ge
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union, Callable
from torchair._ge_concrete_graph.utils import dtype_promote
from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec
from torch.library import Library, impl

from torchair.core.utils import logger

logger.setLevel(logging.DEBUG)

m = Library("custom_define", "DEF")
m.define("npu_scatter_nd_update_op(Tensor(a!) self, Tensor indices, Tensor updates) -> Tensor")


@impl(m, "npu_scatter_nd_update_op", "Meta")
def scatter_nd_update_meta(self, indices, updates):
    return self


@impl(m, "npu_scatter_nd_update_op", "PrivateUse1")
def scatter_nd_update_cpu(self, indices, updates):
    import torch
    shape = list(self.shape)
    result = torch.scatter(torch.zeros_like(self), dim=0, index=indices, src=updates)
    result = self + result
    return result


lib = torch.library.Library("custom", "FRAGMENT")
lib.define("sin_cos(Tensor x, Tensor(a!) out_sin, Tensor(b!) out_cos) -> None")


@torch.library.impl(lib, "sin_cos", "PrivateUse1")
def sin_cos_npu(x, out_sin, out_cos):
    out_sin.copy_(x.sin())
    out_cos.copy_(x.cos())


@torch.library.impl(lib, "sin_cos", "Meta")
def sin_cos(x, out_sin, out_cos):
    pass


def tc_ge_torch_support_auto_functionalization_0001():
      # build graph
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x, y, z):            
            abs_01 = torch.abs(x)
            x = abs_01[:1, :4]
            another_view = abs_01[:1, :4]
            result = torch.ops.custom_define.npu_scatter_nd_update_op(x, y, z)
            out1 = torch.empty_like(x)
            out2 = torch.empty_like(x)
            torch.ops.custom.sin_cos.default(x, out1, out2)
            return result, another_view*10

    input0 = torch.zeros(2, 2, dtype=torch.float32)
    input1 = torch.tensor([[1, 1], [1, 1]])
    input2 = torch.randn(2, 2, dtype=torch.float32)

    # run npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    print("run_torch2.X_subprocess with action type : [npu]")
    device = torch.device("npu:0")
    input0 = input0.to(device)
    input1 = input1.to(device)
    input2 = input2.to(device)
    npu_mode = Network()

    config = torchair.CompilerConfig()
    config.mode = "reduce-overhead"
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    npu_mode = torch.compile(npu_mode, fullgraph=True, backend=npu_backend, dynamic=False)

    npu_mode(input0, input1, input2)

    return 

if __name__ == '__main__':
    tc_ge_torch_support_auto_functionalization_0001()
