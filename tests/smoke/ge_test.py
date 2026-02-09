import logging
import os
import unittest
import dataclasses
from typing import List

import torch
import torch_npu
import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger
import torchair.inference

torch._logging.set_logs(dynamo=logging.INFO)
torch.manual_seed(7)
torch.npu.manual_seed_all(7)
logger.setLevel(logging.DEBUG)


class GeTest(unittest.TestCase):

    @unittest.skipIf(torch.__version__ < "2.6", "pattern_fusion_pass is unsupported when torch < 2.6")
    def test_pattern_pass_batch_matmul_transpose_for_ge(self):
        class DsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2):
                output = torch.matmul(x1, x2).transpose(1, 0)
                return output

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = DsModel()
        model_compile = torch.compile(model, backend=npu_backend)

        x1 = torch.randn(64, 4, 512, dtype=torch.float16, device='npu')
        x2 = torch.randn(64, 512, 128, dtype=torch.float16, device='npu')

        eager_output = model(x1, x2)
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            compile_output = model_compile(x1, x2)

        self.assertTrue(torch.allclose(eager_output, compile_output))

    @unittest.skipIf(torch.__version__ < "2.6", "pattern_fusion_pass is unsupported when torch < 2.6")
    def test_close_pattern_pass_batch_matmul_transpose_for_ge(self):
        class DsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2):
                output = torch.matmul(x1, x2).transpose(1, 0)
                return output

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_config.experimental_config.pattern_fusion_pass = False
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = DsModel()
        model_compile = torch.compile(model, backend=npu_backend)

        x1 = torch.randn(64, 4, 512, dtype=torch.float16, device='npu')
        x2 = torch.randn(64, 512, 128, dtype=torch.float16, device='npu')

        eager_output = model(x1, x2)
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            compile_output = model_compile(x1, x2)

        self.assertTrue(torch.allclose(eager_output, compile_output))

    @unittest.skipIf(torch.__version__ < "2.6", "pattern_fusion_pass is unsupported when torch < 2.6")
    def test_close_pattern_pass_batch_matmul_transpose_for_ge_KN(self):
        class DsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2):
                output = torch.matmul(x1, x2).transpose(1, 0)
                return output

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = DsModel()
        model_compile = torch.compile(model, backend=npu_backend)

        x1 = torch.randn(64, 4, 511, dtype=torch.float16, device='npu')
        x2 = torch.randn(64, 511, 128, dtype=torch.float16, device='npu')

        eager_output = model(x1, x2)
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            compile_output = model_compile(x1, x2)

        self.assertTrue(torch.allclose(eager_output, compile_output))

    @unittest.skipIf(torch.__version__ < "2.6", "pattern_fusion_pass is unsupported when torch < 2.6")
    def test_close_pattern_pass_batch_matmul_transpose_for_ge_view(self):
        class DsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2):
                output = torch.matmul(x1, x2).transpose(0, 1)
                return output

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_config.experimental_config.remove_noop_ops = False
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = DsModel()
        model_compile = torch.compile(model, backend=npu_backend)

        x1 = torch.randn(64, 4, 512, dtype=torch.float16, device='npu')
        x2 = torch.randn(64, 512, 128, dtype=torch.float16, device='npu')

        eager_output = model(x1, x2)
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            compile_output = model_compile(x1, x2)

        self.assertTrue(torch.allclose(eager_output, compile_output))

    @unittest.skipIf(torch.__version__ < "2.6", "pattern_fusion_pass is unsupported when torch < 2.6")
    def test_close_pattern_pass_batch_matmul_transpose_for_ge_view1(self):
        class DsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2):
                output = torch.matmul(x1, x2).transpose(0, 2)
                return output

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_config.experimental_config.remove_noop_ops = False
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = DsModel()
        model_compile = torch.compile(model, backend=npu_backend)

        x1 = torch.randn(64, 4, 512, dtype=torch.float16, device='npu')
        x2 = torch.randn(64, 512, 128, dtype=torch.float16, device='npu')

        eager_output = model(x1, x2)
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            compile_output = model_compile(x1, x2)

        self.assertTrue(torch.allclose(eager_output, compile_output))

    def test_transpose_batchmatmul_convertor_default_perm_y(self):
        class DsModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2, perm_y, batch_split_factor=1):
                out1 = torch_npu.npu_transpose_batchmatmul(x1, x2, batch_split_factor=batch_split_factor)
                out2 = torch_npu.npu_transpose_batchmatmul(x1, x2, perm_y=perm_y, batch_split_factor=batch_split_factor)

                return out1, out2

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_config.experimental_config.remove_noop_ops = False
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = DsModel()
        model_compile = torch.compile(model, backend=npu_backend)

        x1 = torch.randn(4, 16, 128, dtype=torch.float16, device='npu')
        x2 = torch.randn(4, 128, 128, dtype=torch.float16, device='npu')

        compile_output1, compile_output2 = model_compile(x1, x2, (1, 0, 2))
        self.assertTrue(torch.allclose(compile_output1, compile_output2))

    def test_inplace_input_output_option_for_remove_tensormove(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2, x3, x4, x5):
                add = torch.add(x1, 10, out=x1)
                mul = torch.mul(x2, 10, out=x2)
                res1 = torch.add(add, mul)
                res2 = x3 * 100
                res3 = x4 + 10
                res4 = x5 + 100
                return res1, res2, res3, res4

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = Model()
        model_compile = torch.compile(model, backend=npu_backend)

        x1 = torch.randn(10, 21, dtype=torch.float16, device='npu')
        x2 = torch.randn(10, 21, dtype=torch.float16, device='npu')
        x3 = torch.randn(10, 23, dtype=torch.float16, device='npu')
        x4 = torch.randn(10, 24, dtype=torch.float16, device='npu')
        x5 = torch.randn(10, 25, dtype=torch.float16, device='npu')

        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            compile_output1, compile_output2, compile_output3, compile_output4 = model_compile(x1, x2, x3, x4, x5)

        self.assertTrue(
            any("ge.exec.outputReuseInputMemIndexes:" in log for log in cm.output),
            f"not found in logs: {cm.output}"
        )

    def test_inplace_input_output_option_for_remove_tensormove1(self):
        bs = 16
        num_head = 4
        k_head_size = 32
        v_head_size = 64
        num_blocks = 2
        lastDim_k = 16
        block_size = 32
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, key, value, slot_mapping, key_cache, value_cache):
                torch_npu.npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slot_mapping)

        import numpy as np
        key = np.random.randn(bs, num_head, k_head_size).astype(np.float16)
        value = np.random.randn(bs, num_head, v_head_size).astype(np.float16)
        key_cache = np.random.randn(num_blocks, num_head*k_head_size // lastDim_k, block_size, lastDim_k).astype(np.float16)
        value_cache = np.zeros((num_blocks, num_head*v_head_size // lastDim_k, block_size, lastDim_k)).astype(np.float16)
        slot_mapping = np.random.choice(num_blocks * block_size, bs, replace=False).astype(np.int32)

        key_npu = torch.from_numpy(key).npu()
        value_npu = torch.from_numpy(value).npu()
        key_cache_npu = torch.from_numpy(key_cache).npu()
        value_cache_npu = torch.from_numpy(value_cache).npu()
        slot_mapping_npu = torch.from_numpy(slot_mapping).npu()

        npu_config = torchair.CompilerConfig()
        npu_config.mode = "max-autotune"
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = Model()
        model_compile = torch.compile(model, backend=npu_backend)

        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model_compile(key_npu, value_npu, slot_mapping_npu, key_cache_npu, value_cache_npu)

        self.assertTrue(
            any("ge.exec.outputReuseInputMemIndexes:" in log for log in cm.output),
            f"not found in logs: {cm.output}"
        )

    def test_inplace_input_output_option_for_cache_compile(self):
        config = CompilerConfig()

        @dataclasses.dataclass
        class InputMeta:
            data: torch.Tensor
            is_prompt: bool

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 1)
                self.linear2 = torch.nn.Linear(2, 1)
                for param in self.parameters():
                    torch.nn.init.ones_(param)

                self.cached_prompt = torchair.inference.cache_compile(self.prompt, config=config)
                self.cached_decode = torchair.inference.cache_compile(self.decode, config=config)

            def forward(self, x: InputMeta, kv: List[torch.Tensor]):
                if x.is_prompt:
                    return self.cached_prompt(x, kv)
                return self.cached_decode(x, kv)

            def _forward(self, x, kv):
                return self.linear2(x.data) + self.linear2(kv[0])

            def prompt(self, x, y):
                return self._forward(x, y)

            def decode(self, x, y):
                return self._forward(x, y)

        x = InputMeta(data=torch.randn(2, 2).npu(), is_prompt=True)
        kv = [torch.randn(2, 2).npu()]
        model = Model().npu()
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            res_prompt = model(x, kv)
        self.assertFalse(
            any("ge.exec.outputReuseInputMemIndexes:" in log for log in cm.output),
            f"not found in logs: {cm.output}"
        )
        x.is_prompt = False
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            res_decode = model(x, kv)
        self.assertFalse(
            any("ge.exec.outputReuseInputMemIndexes:" in log for log in cm.output),
            f"not found in logs: {cm.output}"
        )


class GeTestViewOptimizeWithScope(unittest.TestCase):
    # ---------------------------------------------------------------------------
    # Superkernel scope + view 优化互斥解开 用例规划 (PR 2607)
    # ---------------------------------------------------------------------------
    # 基础场景
    # 1. test_view_optimize_off: 未打开开关 (enable_view_optimize=False)
    # 2. test_view_optimize_on_no_scope: 打开开关、无 scope
    # 3. test_view_optimize_on_view_outside_sk_scope: 打开开关 + SK，view 在 scope 外
    # 4. test_view_optimize_on_view_inside_sk_scope: 打开开关 + SK，view 在 scope 内
    # 5. test_view_optimize_on_multi_scope_types: 打开开关 + 多 scope 类型 (SK + stream)
    #
    # 扩展场景
    # 6. test_view_optimize_on_sk_only_no_view: 仅 SK、无 view（回归，不破坏 SK）
    # 7. test_view_optimize_on_sk_none_with_view: super_kernel(None) + view，仍 only_super_kernel
    # 8. test_view_optimize_on_view_chain_inside_sk: SK 内连续 view 链 (view->transpose->view->add)
    # 9. test_view_optimize_on_reshape_permute_inside_sk: SK 内多种 view 算子 (reshape/permute)
    # 10. test_view_optimize_on_view_chain_span_scope: view 链横跨 scope（外 view -> 内计算）
    # 11. test_view_optimize_on_view_inside_then_outside: scope 内 view 结果在 scope 外再使用
    # 12. test_view_optimize_on_nested_sk_only: 两层 SK（仅 SK），view 在内层
    # 13. test_view_optimize_on_two_segments_view: 两段 view（一段 scope 外、一段 scope 内）
    # 14. test_view_optimize_off_with_sk: 未打开开关但有 SK（组合回归）
    # ---------------------------------------------------------------------------

    def test_view_optimize_off(self):
        """未打开开关：enable_view_optimize=False，view 不优化，结果正确。"""
        class Model(torch.nn.Module):
            def forward(self, x):
                v = x.view(2, 6)
                t = v.transpose(0, 1)
                return t + 1.0

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = False
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        eager_out = Model()(x)
        with torch.no_grad():
            compile_out = model(x)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_no_scope(self):
        """打开开关、无 scope：view 反推生效，结果正确。"""
        class Model(torch.nn.Module):
            def forward(self, x):
                v = x.view(2, 6)
                t = v.transpose(0, 1)
                return t + 1.0

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        eager_out = Model()(x)
        with torch.no_grad():
            compile_out = model(x)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_view_outside_sk_scope(self):
        """打开开关 + SK：view 在 scope 外，反推在 scope 外执行，结果正确。"""
        class Model(torch.nn.Module):
            def forward(self, x, a, b):
                v = x.view(2, 4)
                t = v.transpose(0, 1)
                with torchair.scope.super_kernel('sk1', ''):
                    out = torch.add(t, a) + b
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(2, 4, dtype=torch.float32, device='npu')
        a = torch.randn(4, 2, dtype=torch.float32, device='npu')
        b = torch.randn(4, 2, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a, b)
        with torch.no_grad():
            compile_out = model(x, a, b)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_view_inside_sk_scope(self):
        """打开开关 + SK：view 在 scope 内，解开互斥后 view 反推仍生效，结果正确。"""
        class Model(torch.nn.Module):
            def forward(self, x, a):
                with torchair.scope.super_kernel('sk1', ''):
                    v = x.view(2, 6)
                    t = v.transpose(0, 1)
                    out = t + a
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        a = torch.randn(6, 2, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a)
        with torch.no_grad():
            compile_out = model(x, a)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_multi_scope_types(self):
        """打开开关 + 多 scope 类型 (SK + npu_stream_switch)：非仅 SK 时走反推，结果正确。"""
        class Model(torch.nn.Module):
            def forward(self, x, a, b):
                v = x.view(2, 4)
                t = v.transpose(0, 1)
                with torchair.scope.super_kernel('sk1', ''):
                    with torchair.scope.npu_stream_switch('stream1', 0):
                        out = torch.add(t, a) + b
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(2, 4, dtype=torch.float32, device='npu')
        a = torch.randn(4, 2, dtype=torch.float32, device='npu')
        b = torch.randn(4, 2, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a, b)
        with torch.no_grad():
            compile_out = model(x, a, b)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_sk_only_no_view(self):
        """仅 SK、无 view：回归，确保 SK 行为不被破坏。"""
        class Model(torch.nn.Module):
            def forward(self, a, b):
                with torchair.scope.super_kernel('sk1', ''):
                    out = torch.add(a, b)
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        a = torch.randn(2, 4, dtype=torch.float32, device='npu')
        b = torch.randn(2, 4, dtype=torch.float32, device='npu')
        eager_out = Model()(a, b)
        with torch.no_grad():
            compile_out = model(a, b)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_sk_none_with_view(self):
        """super_kernel(None) + view：仍为 only_super_kernel，view 反推生效。"""
        class Model(torch.nn.Module):
            def forward(self, x, a):
                with torchair.scope.super_kernel(None):
                    v = x.view(2, 6)
                    t = v.transpose(0, 1)
                    out = t + a
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        a = torch.randn(6, 2, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a)
        with torch.no_grad():
            compile_out = model(x, a)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_view_chain_inside_sk(self):
        """SK 内连续 view 链：view -> transpose -> view -> add，整条链在 SK 内。"""
        class Model(torch.nn.Module):
            def forward(self, x, a):
                with torchair.scope.super_kernel('sk1', ''):
                    v1 = x.view(2, 6)
                    t = v1.transpose(0, 1)
                    v2 = t.view(3, 4)
                    out = v2 + a
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        a = torch.randn(3, 4, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a)
        with torch.no_grad():
            compile_out = model(x, a)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_reshape_permute_inside_sk(self):
        """SK 内多种 view 算子：reshape、permute 在 SK 内，结果正确。"""
        class Model(torch.nn.Module):
            def forward(self, x, a):
                with torchair.scope.super_kernel('sk1', ''):
                    r = x.reshape(2, 6)
                    p = r.permute(1, 0)
                    out = p + a
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        a = torch.randn(6, 2, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a)
        with torch.no_grad():
            compile_out = model(x, a)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_view_chain_span_scope(self):
        """View 链横跨 scope：scope 外 view -> scope 内用该 tensor 计算。"""
        class Model(torch.nn.Module):
            def forward(self, x, a, b):
                v = x.view(2, 4)
                t = v.transpose(0, 1)
                with torchair.scope.super_kernel('sk1', ''):
                    mid = t + a
                out = mid + b
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(2, 4, dtype=torch.float32, device='npu')
        a = torch.randn(4, 2, dtype=torch.float32, device='npu')
        b = torch.randn(4, 2, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a, b)
        with torch.no_grad():
            compile_out = model(x, a, b)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_view_inside_then_outside(self):
        """Scope 内 view 结果在 scope 外再使用：SK 内 view -> 出 scope 再计算。"""
        class Model(torch.nn.Module):
            def forward(self, x, a, b):
                with torchair.scope.super_kernel('sk1', ''):
                    v = x.view(2, 6)
                    t = v.transpose(0, 1)
                    mid = t + a
                out = mid + b
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        a = torch.randn(6, 2, dtype=torch.float32, device='npu')
        b = torch.randn(6, 2, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a, b)
        with torch.no_grad():
            compile_out = model(x, a, b)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_nested_sk_only(self):
        """两层 SK（仅 SK）：view 在内层，has_only_super_kernel 仍为 True。"""
        class Model(torch.nn.Module):
            def forward(self, x, a):
                with torchair.scope.super_kernel('sk_outer', ''):
                    with torchair.scope.super_kernel('sk_inner', ''):
                        v = x.view(2, 6)
                        out = v + a
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        a = torch.randn(2, 6, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a)
        with torch.no_grad():
            compile_out = model(x, a)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_on_two_segments_view(self):
        """两段 view：一段在 scope 外、一段在 scope 内。"""
        class Model(torch.nn.Module):
            def forward(self, x, a):
                v1 = x.view(2, 6)
                with torchair.scope.super_kernel('sk1', ''):
                    v2 = v1.view(3, 4)
                    out = v2 + a
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = True
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(3, 4, dtype=torch.float32, device='npu')
        a = torch.randn(3, 4, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a)
        with torch.no_grad():
            compile_out = model(x, a)
        self.assertTrue(torch.allclose(eager_out, compile_out))

    def test_view_optimize_off_with_sk(self):
        """未打开开关但有 SK：view 不优化，SK 内计算，组合回归。"""
        class Model(torch.nn.Module):
            def forward(self, x, a, b):
                v = x.view(2, 4)
                with torchair.scope.super_kernel('sk1', ''):
                    out = v + a + b
                return out

        config = torchair.CompilerConfig()
        config.experimental_config.enable_view_optimize = False
        backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(Model(), backend=backend)
        x = torch.randn(2, 4, dtype=torch.float32, device='npu')
        a = torch.randn(2, 4, dtype=torch.float32, device='npu')
        b = torch.randn(2, 4, dtype=torch.float32, device='npu')
        eager_out = Model()(x, a, b)
        with torch.no_grad():
            compile_out = model(x, a, b)
        self.assertTrue(torch.allclose(eager_out, compile_out))


if __name__ == '__main__':
    unittest.main()