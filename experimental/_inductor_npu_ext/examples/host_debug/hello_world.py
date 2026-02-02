import torch
import inductor_npu_ext

inductor_npu_ext._stub_debugging_host_only()


@torch.compile(dynamic=True)
def hello_world(x, y):
    return (x + y).sum(dim=0)


x = torch.randn(32, 1024)
y = torch.randn(1, 1024)
result = hello_world(x, y)
