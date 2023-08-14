
from typing import Any, Dict, List, Tuple, Union
from torch._functorch.aot_autograd import aot_module_simplified
import torch
import functools

import torchair as tng
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.configs.compiler_config import CompilerConfig

import logging
from torchair.core.utils import logger
logger.setLevel(logging.DEBUG)

config = CompilerConfig()
npu_backend = tng.get_export_backend(compiler_config=config)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.tensor([[1.1, 1.1], [1.1, 1.1]]))
        self.p2  = torch.nn.Parameter(torch.tensor([[2.2, 2.2], [2.0, 2.0]]))

    def forward(self, x, y):
        x = x + self.p + self.p2
        return torch.add(x, y)


model = Model()
model = torch.compile(model, backend=npu_backend, dynamic=True)
x = torch.randn(2, 2)
y = torch.randn(2, 2)
model(x, y)
