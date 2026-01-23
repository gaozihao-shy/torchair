import torch
import torch_npu
import npu_extension_for_inductor

@torch.compile
def example_function(x, y):
    return torch.sum(x + y, dim=1)

x = torch.randn(8, 128, 24).npu()
y = torch.randn(8, 128, 24).npu()

result = example_function(x, y)