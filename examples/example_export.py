from typing import Any, Dict, List, Tuple, Union
from torch._functorch.aot_autograd import aot_module_simplified
import torch
import functools

import torchair
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.configs.compiler_config import CompilerConfig

import logging
from torchair.core.utils import logger

logger.setLevel(logging.INFO)

class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x + y
        z = torch.cat((x, y), 0)
        return z.size(), x


model = Model()
x = torch.randn(2, 4)
y = torch.randn(2, 4)


torchair.dynamo_export(x, y, model=model, export_path="./test_export_file", dynamic=False)
torchair.dynamo_export(x, y, model=model, dynamic=True)
