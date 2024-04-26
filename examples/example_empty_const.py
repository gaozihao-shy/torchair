import logging
import torch
import torch.nn as nn
import torch_npu
import torchair as tng
from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger

logger.setLevel(logging.DEBUG)

config = CompilerConfig()
npu_backend = tng.get_npu_backend(compiler_config=config)


def test_view_const():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, a):
            return a.view([-1])

    bf16_tensor = torch.randn(3, 1).to(torch.bfloat16).to("npu:0")
    model = Model().npu()
    npu_model = torch.compile(model, backend=npu_backend, dynamic=False)
    npu_res1 = npu_model(bf16_tensor)
    res1 = model(bf16_tensor)
    assert npu_res1.equal(res1)


def test_empty_tensor_static():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, a, b):
            b = b + 1
            c = a[0:1, :]
            d = torch.cat((b, c), -1)
            return d

    bf16_tensor = torch.randn(3, 0).to(torch.bfloat16).to("npu:0")
    bf16_tensor2 = torch.randn(1, 1).to(torch.bfloat16).to("npu:0")
    f16_tensor = torch.randn(3, 0).to(torch.float16).to("npu:0")
    f16_tensor2 = torch.randn(1, 1).to(torch.float16).to("npu:0")
    f32_tensor = torch.randn(3, 0).to(torch.float32).to("npu:0")
    f32_tensor2 = torch.randn(1, 1).to(torch.float32).to("npu:0")
    model = Model().npu()
    npu_model = torch.compile(model, backend=npu_backend, dynamic=False)
    npu_res2 = npu_model(f16_tensor, f16_tensor2)
    npu_res1 = npu_model(bf16_tensor, bf16_tensor2)
    npu_res3 = npu_model(f32_tensor, f32_tensor2)
    res1 = model(bf16_tensor, bf16_tensor2)
    res2 = model(f16_tensor, f16_tensor2)
    res3 = model(f32_tensor, f32_tensor2)
    assert npu_res1.equal(res1)
    assert npu_res2.equal(res2)
    assert npu_res3.equal(res3)


def test_empty_tensor_dynamic():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, a, b):
            b = b + 1
            c = a[0:1, :]
            d = torch.cat((b, c), -1)
            return d

    bf16_tensor = torch.randn(3, 0).to(torch.bfloat16).to("npu:0")
    bf16_tensor2 = torch.randn(1, 1).to(torch.bfloat16).to("npu:0")
    f16_tensor = torch.randn(3, 0).to(torch.float16).to("npu:0")
    f16_tensor2 = torch.randn(1, 1).to(torch.float16).to("npu:0")
    f32_tensor = torch.randn(3, 0).to(torch.float32).to("npu:0")
    f32_tensor2 = torch.randn(1, 1).to(torch.float32).to("npu:0")
    model = Model().npu()
    npu_model = torch.compile(model, backend=npu_backend, dynamic=True)
    npu_res2 = npu_model(f16_tensor, f16_tensor2)
    npu_res1 = npu_model(bf16_tensor, bf16_tensor2)
    npu_res3 = npu_model(f32_tensor, f32_tensor2)
    res1 = model(bf16_tensor, bf16_tensor2)
    res2 = model(f16_tensor, f16_tensor2)
    res3 = model(f32_tensor, f32_tensor2)
    assert npu_res1.equal(res1)
    assert npu_res2.equal(res2)
    assert npu_res3.equal(res3)


def mp():
    test_empty_tensor_dynamic()
    print("==================case 1 pass =============================", flush=True)
    test_empty_tensor_static()
    print("==================case 2 pass =============================", flush=True)
    test_view_const()
    print("==================case 3 pass =============================", flush=True)


if __name__ == '__main__':
    mp()
