import os

os.environ['TNG_LOG_LEVEL'] = '0'
import unittest
import torch
import torch_npu.npu as npu

import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair.ge_concrete_graph import ge_apis as ge

import logging
from torchair.core.utils import logger

logger.setLevel(logging.DEBUG)

config = CompilerConfig()
config.aoe_config.aoe_mode = "1"
config.debug.graph_dump.type = "pbtxt"
config.jit_compile = False
dynamic_npu_backend = torchair.get_npu_backend(compiler_config=config)
static_config = CompilerConfig()
static_config.aoe_config.aoe_mode = "1"
static_config.debug.graph_dump.type = "pbtxt"
static_config.jit_compile = True
static_npu_backend = torchair.get_npu_backend(compiler_config=static_config)
device = 'privateuseone'


class TorchairNPUSt(unittest.TestCase):
    def test_dynamic_npu_graph_executor(self):
        logger.debug(f'start to test_dynamic_npu_graph_executor----------------------')

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                return torch.add(x, y)

        model = torch.compile(Model(), backend=dynamic_npu_backend, dynamic=True)
        x = torch.randn(512, 1024, 1024).to(device)
        y = torch.randn(512, 1024, 1024).to(device)
        # npu
        model(x, y)
        model(x, y)

    def test_static_npu_graph_executor(self):
        logger.debug(f'start to test_static_npu_graph_executor----------------------')

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                return torch.add(x, y)

        config.jit_compile = True
        model = torch.compile(Model(), backend=static_npu_backend, dynamic=True)
        x = torch.randn(512, 1024, 1024).to(device)
        y = torch.randn(512, 1024, 1024).to(device)
        model(x, y)
        model(x, y)

    def test_dynamic_npu_graph_executor_by_cpu_tensor(self):
        logger.debug(f'start to test_dynamic_npu_graph_executor_by_cpu_tensor----------------------')

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                return torch.add(x, y)

        model = torch.compile(Model(), backend=dynamic_npu_backend, dynamic=True)
        x = torch.randn(512, 1024, 1024)
        y = torch.randn(512, 1024, 1024)
        model(x, y)

    def test_static_npu_graph_executor_by_cpu_tensor(self):
        logger.debug(f'start to test_static_npu_graph_executor_by_cpu_tensor----------------------')

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                return torch.add(x, y)

        model = torch.compile(Model(), backend=static_npu_backend, dynamic=True)
        x = torch.randn(512, 1024, 1024)
        y = torch.randn(512, 1024, 1024)
        model(x, y)


if __name__ == '__main__':
    unittest.main()
