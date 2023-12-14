import npu_extension_for_inductor
import torch


@torch.compile(dynamic=True)
def test_abs(x):
    return torch.abs(x)


x = torch.full((2, 3), -1.0, dtype=torch.float16)

print("Input:", x, flush=True)
y = test_abs(x)
print("Output:", y, flush=True)
