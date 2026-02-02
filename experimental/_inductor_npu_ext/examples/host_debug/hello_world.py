import torch
import inductor_npu_ext

inductor_npu_ext._stub_debugging_host_only()

@torch.compile
def test_add_sum(x, y):
    return torch.add(x, y).sum()

x = torch.randn(32, 1024)
y = torch.randn(1, 1024)

out = test_add_sum(x, y)