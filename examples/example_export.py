from typing import Any, Dict, List, Tuple, Union
from torch._functorch.aot_autograd import aot_module_simplified
import torch
import functools

import torchair
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.configs.compiler_config import CompilerConfig

import logging
from torchair.core.utils import logger

# logger.setLevel(logging.DEBUG)

config = CompilerConfig()
config.debug.graph_dump.type = "pbtxt"


class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        # z = torch.cat((x, y), 0)
        # return z.size()[1] * 2, z.size()[1] * 2
        return x.size()


model = Model()
x = torch.randn(2, 4)
y = torch.randn(2, 4)

# npu_backend = torchair.get_npu_backend(compiler_config=config)
# model = torch.compile(model, backend=npu_backend, dynamic=True)
# with torch.no_grad():
#     print(model(x, y))
torchair.dynamo_export(x, y, model=model)
# torchair.dynamo_export(x, y, model=model, export_path="./test_export_file", dynamic=False)
