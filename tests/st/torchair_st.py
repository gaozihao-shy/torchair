import unittest
import torch

import torchair
from torchair.configs.compiler_config import CompilerConfig
aten = torch.ops.aten

import logging
from torchair.core.utils import logger
logger.setLevel(logging.DEBUG)

config = CompilerConfig()
config.aoe_config.aoe_mode = "1"
config.debug.graph_dump.type = "pbtxt"
npu_backend = torchair.get_npu_backend(compiler_config=config)

class AddModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.add(x, y)

class SplitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = torch.cat([torch.ones(x.size()), torch.ones(y.size())])
        x = torch.ones(x.size())
        x = torch.split(x, 2)
        return x[-1], x[0]

class MulModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.mul(x, y)

class MatMulModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.matmul(x, y)

class EqModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.eq(x, y)
    
class TorchairSt(unittest.TestCase):
    def test_add(self):
        model = torch.compile(AddModel(), backend = npu_backend, dynamic = True)
        model(torch.randn(2, 2), torch.randn(2, 2))

    def test_split(self):
        model = torch.compile(SplitModel(), backend=npu_backend, dynamic = True)
        model(torch.randn(2, 2), torch.randn(2, 2))

    def test_mul(self):
        model = torch.compile(MulModel(), backend=npu_backend, dynamic=True)
        model(torch.randn(2, 2), torch.randn(2, 2))

    def test_matmul(self):
        model = torch.compile(MatMulModel(), backend=npu_backend, dynamic = False)
        model(torch.randn(2, 2, dtype = float), torch.randn(2, 2 ,dtype = float))

    def test_eq(self):
        model = torch.compile(EqModel(), backend=npu_backend, dynamic=False)
        model(torch.randn(2, 2, dtype = float), torch.randn(2, 2 ,dtype = float))

if __name__ == '__main__':
    unittest.main()
