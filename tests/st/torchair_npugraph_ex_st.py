import logging
import os
import re
import sys
from typing import Tuple, List
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F
import _privateuse1_backend
from torch import fx
from torch import nn
from torch.fx import Node, Proxy
import sympy

import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger
from torchair.inference._cache_compiler import CompiledModel, ModelCacheSaver
from torchair._acl_concrete_graph.utils import reconstruct_args_kwargs, WeakRef, LazyMessage
from torchair.configs.npugraphex_config import _process_kwargs_options
from torchair.configs._option_base import CallableValue

from torchair_st_stub_aclgraph_utils import (
    StubNpu,
    StubUtils,
    patch_ops_npu_module,
    patch_torch_point_npu_module,
    patch_torch_npu_module,
    forbidden_attr,
    register_custom_ops,
)
from torchair_st_utils import capture_logger, capture_warnings, generate_faked_module, register_is_npu, create_cat_optimization_pass_wrapper


logger.setLevel(logging.DEBUG)


_get_pool_id = None

npu_device = _privateuse1_backend.npu_device()
torch.utils.rename_privateuse1_backend("npu")
torch._register_device_module('npu', generate_faked_module())


def register_npugraph_ex_backend():
    from torch._dynamo import register_backend as _register_npu_backend
    import npugraph_ex

    config = CompilerConfig()
    config.mode = "npugraph_ex"
    npugraph_ex_backend = npugraph_ex.get_npu_backend(compiler_config=config)
    _register_npu_backend(npugraph_ex_backend, "npugraph_ex")

class NpugraphExSt(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)
        self.original_npu_module = None
        self.original_torch_point_npu_module = None
        self.original_torch_npu_module = None
        self.stub_module = StubNpu()
        register_custom_ops()
        register_is_npu()

    def setUp(self) -> None:
        self.original_npu_module = patch_ops_npu_module(self.stub_module)
        self.original_torch_point_npu_module = patch_torch_point_npu_module(self.stub_module)
        self.original_torch_npu_module = patch_torch_npu_module(self.stub_module)
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        self.call_bak = AclConcreteGraph.__call__
        from torchair.inference._cache_compiler import CacheBackend
        self.cachebackend_fw_compiler = CacheBackend.fw_compiler
        from torchair._acl_concrete_graph import cat_optimization
        self.optimize_cat_with_out_tensor = cat_optimization.optimize_cat_with_out_tensor
        register_npugraph_ex_backend()
        return super().setUp()

    def tearDown(self) -> None:
        torch.ops.npu = self.original_npu_module
        torch.npu = self.original_torch_point_npu_module
        sys.modules['torch_npu'] = self.original_torch_npu_module
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = self.call_bak
        from torchair.inference._cache_compiler import CacheBackend
        CacheBackend.fw_compiler = self.cachebackend_fw_compiler
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = self.optimize_cat_with_out_tensor
        return super().tearDown()

    def test_aclgraph_capture_and_replay(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 2)
                self.linear2 = torch.nn.Linear(2, 2)

            def forward(self, x):
                ln1 = self.linear1(x)
                ln2 = self.linear2(x)
                return ln1 + ln2
        model = torch.compile(Model(), backend="npugraph_ex", options={"clone_input": False}, dynamic=False)
        x = torch.randn([3, 2])
        for i in range(2):
            model(x)
   

if __name__ == '__main__':
    unittest.main()
