
from typing import Any, Dict, List, Tuple, Union
from torch._functorch.aot_autograd import aot_module_simplified
import torch
import functools

import torchair
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.configs.compiler_config import CompilerConfig

import logging
from torchair.core.utils import logger
logger.setLevel(logging.DEBUG)

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # self.linear = torch.nn.Linear(2, 2)
        # self.p = torch.nn.Parameter(torch.tensor([[1.1, 1.1], [1.1, 1.1]]))
        # self.p2  = torch.nn.Parameter(torch.tensor([[2.2, 2.2], [2.0, 2.0]]))
        self.p = torch.nn.Parameter(torch.tensor([1], dtype=torch.float32))

    def forward(self, x, y):
        # x = self.linear(y)
        # x = x + self.p + self.p2
        x = x + self.p
        return torch.add(x, y), x

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.add(x, y)

model = Model()
x = torch.randn(2, 2)
y = torch.randn(2, 2)

torchair.dynamo_export(x, y, model=model, export_path="./test_export_file", dynamic=True)
