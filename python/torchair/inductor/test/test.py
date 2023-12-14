import npu_extension_for_inductor
import torch


@torch.compile(dynamic=True)
def test_abs(x):
    return torch.abs(x)


x = torch.ones(2, 2, dtype=torch.float16)
test_abs(x)
