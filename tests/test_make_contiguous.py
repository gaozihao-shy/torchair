# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import unittest
import os
os.environ["ASCEND_MAKE_CLONE_CONTIGUOUS"] = "1"
os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0" # 关闭FX图缓存，确保每次都重新生成图
os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "0" # 关闭Autograd缓存，确保每次都重新生成梯度图
os.environ["TORCH_COMPILE_DEBUG"] = "1" # 启用调试模式，生成更多调试信息
os.environ["ASCIR_NOT_READY"] = "1" # 设置为0就会走到实际的AscIR流程
import torch
import torch.nn as nn

from torch_npu import _inductor
import torch_npu
import npu_extension_for_inductor

do_stub_test = os.getenv("ASCIR_NOT_READY", None) == "1"
if not do_stub_test:
    import torch_npu

class InductorNpuBackendTest(unittest.TestCase):
    def __init__(self, methodName="runTest"):
        super().__init__(methodName)
        self.device = torch.device("npu") if not do_stub_test else torch.device("cpu")

    def test_contiguous_pass_onlytranspose(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = x.t()
                return y

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        eager_output1 = model(input1)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_transpose_add(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                return x + y

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        input2 = torch.rand(10, 10, device=self.device)
        eager_output1 = model(input1.t(), input2)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1.t(), input2)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_transpose_add_transpose(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                res = x.t()
                out = res+ y.t()
                return out

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        input2 = torch.rand(10, 10, device=self.device)
        eager_output1 = model(input1, input2)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1, input2)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_permute_permute(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x.permute(0, 1)

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        eager_output1 = model(input1)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_add_transpose_reshape_add(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = x + x
                y = y.transpose(1, 2).reshape(1, 20, 50)
                return torch.add(y, 10)

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, 10, device=self.device)
        eager_output1 = model(input1)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_add_permute_permute_add(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                y = x + x
                y = y.permute(0, 2, 1).permute(0, 2, 1)
                return x + y

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, 10, device=self.device)
        eager_output1 = model(input1)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_many_operation(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                out1 = torch.softmax(x, dim=-1)
                out2 = torch.sum(y, dim=-1, keepdim=True)
                exp = x.exp()
                exp1 = exp.transpose(1, 0)
                out3 = torch.add(exp , exp1)
                out3 = torch.softmax(out3, dim=-1)
                return out1, out2, out3

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        input2 = torch.rand(10, 10, device=self.device)
        eager_output1, eager_output2, eager_output3 = model(input1.t(), input2.t())
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1, compile_output2, compile_output3 = opt_model(input1.t(), input2.t())

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)
        assert torch.allclose(eager_output2, compile_output2, atol=1e-5, rtol=1e-3)
        assert torch.allclose(eager_output3, compile_output3, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_many_contiguous_operation(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                out1 = torch.softmax(x, dim=-1)
                out2 = torch.sum(y, dim=-1, keepdim=True)
                exp = x.exp()
                out3 = torch.add(exp , 10)
                out3 = torch.softmax(out3, dim=-1)
                return out1, out2, out3

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        input2 = torch.rand(10, 10, device=self.device)
        eager_output1, eager_output2, eager_output3 = model(input1, input2)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1, compile_output2, compile_output3 = opt_model(input1, input2)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)
        assert torch.allclose(eager_output2, compile_output2, atol=1e-5, rtol=1e-3)
        assert torch.allclose(eager_output3, compile_output3, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_matmul_tensor(self):
        class Model(nn.Module):
            def __init__(self, dim: int):
                super(Model, self).__init__()
                self.weight = nn.Parameter(torch.randn(dim, dim), requires_grad=False)
                self.bias = nn.Parameter(torch.randn(dim), requires_grad=False)
                self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)

            def forward(self, x: torch.Tensor):
                out = torch.matmul(x, self.weight) * self.scale + self.bias
                out = torch.nn.functional.softmax(out, dim=-1)
                return out

        dim = 64
        model = Model(dim).npu(device=self.device)

        input1 = torch.randn(32, dim, device=self.device)
        eager_output1 = model(input1)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_point1(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                out = x.t()
                out = x.exp()
                return out.t()

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        eager_output1 = model(input1)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1 = opt_model(input1)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)

    def test_contiguous_pass_point2(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                out1 = x + y.t()
                out2 = x + x.t()
                out3 = x.t() + y.t()
                out4 = x.t() + y
                return out1, out2, out3, out4

        model = Model().npu(device=self.device)

        input1 = torch.rand(10, 10, device=self.device)
        input2 = torch.rand(10, 10, device=self.device)
        eager_output1, eager_output2, eager_output3, eager_output4 = model(input1, input2)
        opt_model = torch.compile(model, dynamic=True, fullgraph=True)
        compile_output1, compile_output2, compile_output3, compile_output4 = opt_model(input1, input2)

        assert torch.allclose(eager_output1, compile_output1, atol=1e-5, rtol=1e-3)
        assert torch.allclose(eager_output2, compile_output2, atol=1e-5, rtol=1e-3)
        assert torch.allclose(eager_output3, compile_output3, atol=1e-5, rtol=1e-3)
        assert torch.allclose(eager_output4, compile_output4, atol=1e-5, rtol=1e-3)

# if __name__ == '__main__':
#     unittest.main()