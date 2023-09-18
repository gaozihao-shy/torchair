import sys
sys.path.append("..")
from typing import Any, Dict, List, Tuple, Union
from torch._functorch.aot_autograd import aot_module_simplified
import torch
import functools
import torch_npu
import torchair as tng
from torchair.ge_concrete_graph import ge_apis as ge
from torchair.configs.compiler_config import CompilerConfig

import logging
from torchair.core.utils import logger
from torch.library import Library, impl

logger.setLevel(logging.DEBUG)

config = CompilerConfig()
config.aoe_config.aoe_mode = "1"
config.debug.graph_dump.type = "pbtxt"

npu_backend = tng.get_npu_backend(compiler_config=config)

m = Library("npu", "IMPL", "Meta")
@impl(m, "npu_rotary_mul")
def rotary_mul_forward(self, r1, r2):
    return self

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        return torch.ops.npu.npu_rotary_mul(x, y, z)

def main():
    shape_list = [2, 8192, 5, 129], [1, 8192, 1, 128], [1, 8192, 1, 128]
    embedding, cosine, sine = [torch.randn(shape, dtype=torch.float32).npu() for shape in shape_list]
    with torch.no_grad():
        model = Model()
        model = torch.compile(model, backend=npu_backend, dynamic=False)
        compile_output = model(embedding, cosine, sine)
    eager_output = torch.ops.npu.npu_rotary_mul(embedding, cosine, sine)
    print(eager_output == compile_output)

if __name__ == "__main__":
    main()
