import os
os.environ['TORCH_COMPILE_DEBUG']='1'

import logging
import unittest
from typing import Set

from npu_extension_for_inductor.npu import NPUKernel
import npu_extension_for_inductor
from torch._inductor.virtualized import V
import torch

logging.basicConfig(level=logging.INFO)


class KernelCapture:
    def __init__(self):
        self.kernels: Set[NPUKernel] = set()
        self.origin = V.set_kernel_handler

    def watch_npu_kernel(self, kernel):
        if isinstance(kernel, NPUKernel):
            self.kernels.add(kernel)
        return self.origin(kernel)

    def kernel(self, index):
        return sorted(self.kernels, key=lambda k: int(k.kernel_name[9:]))[index]

    def graph(self, index):
        return self.kernel(index).graph

    def graph_str(self, index, replace_name):
        graph = self.graph(index)
        return graph.codegen(graph.name).getvalue().replace(graph.name, replace_name)

    def __enter__(self):
        self.kernels.clear()
        self.origin = V.set_kernel_handler
        V.set_kernel_handler = self.watch_npu_kernel
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        V.set_kernel_handler = self.origin


class BuildGraphTest(unittest.TestCase):
    def assert_graph_equal(self, actual, expect):
        def str_to_graph_lines(s: str):
            lines = [line.strip() for line in s.split('\n') if line.strip()]
            for start, line in enumerate(lines):
                if "ascir.HintGraph" in line:
                    return lines[start:]
            assert False, "Can't find graph definition"

        actual = str_to_graph_lines(actual)
        expect = str_to_graph_lines(expect)
        self.assertEqual(len(actual), len(expect))
        for i in range(len(actual)):
            if actual[i] != expect[i]:
                self.assertEqual(actual[i].replace('TrueDiv', 'Div').replace('truediv', 'div'),
                                 expect[i].replace('TrueDiv', 'Div').replace('truediv', 'div'))

    def test_recompile_kernel_graph(self):
        @torch.compile(dynamic=True)
        def test_abs(x):
            x = torch.abs(x)
            return x

        with KernelCapture() as kernel_capture:
            test_abs(torch.ones(6, dtype=torch.float16))
            test_abs(torch.ones(2, 4, dtype=torch.float16))

        self.assertEqual(len(kernel_capture.kernels), 2)

    # def test_abs_graph(self):
    #     @torch.compile(dynamic=True)
    #     def test_abs(x):
    #         x = torch.abs(x)
    #         return x
    #
    #     with KernelCapture() as kernel_capture:
    #         x = torch.ones(2, 3, dtype=torch.float16)
    #         test_abs(x)
    #
    #     self.assertEqual(len(kernel_capture.kernels), 1)
    #     self.assert_graph_equal(kernel_capture.graph_str(0, "NpuKernel0Graph"), f"""
    #             NpuKernel0Graph = ascir.HintGraph('NpuKernel0Graph')
    #             s0 = NpuKernel0Graph.create_size("s0")
    #             s1 = NpuKernel0Graph.create_size("s1")
    #             z0 = NpuKernel0Graph.create_axis("z0", s0 * s1)
    #             arg2_1 = ascir.ops.Data('arg2_1')
    #             arg2_1.attr.sched.exec_order = 0
    #             arg2_1.y.dtype = ascir.dtypes.float16
    #             load = ascir.ops.Load('load')
    #             load.attr.sched.exec_order = 1
    #             load.attr.sched.axis = [z0]
    #             load.x = arg2_1.y
    #             load.y.axis = [z0]
    #             load.y.strides = [ascir.SizeExpr()]
    #             load.y.size = [s0 * s1]
    #             abs = ascir.ops.Abs('abs')
    #             abs.attr.sched.exec_order = 2
    #             abs.attr.sched.axis = [z0]
    #             abs.x = load.y
    #             abs.y.axis = [z0]
    #             abs.y.strides = [ascir.SizeExpr()]
    #             abs.y.size = [s0 * s1]
    #             store = ascir.ops.Store('store')
    #             store.attr.sched.exec_order = 3
    #             store.attr.sched.axis = [z0]
    #             store.x = abs.y
    #             store.y.axis = [z0]
    #             store.y.strides = [ascir.SizeExpr()]
    #             store.y.size = [s0 * s1]
    #             buf0 = ascir.ops.Output('buf0')
    #             buf0.attr.sched.exec_order = 4
    #             buf0.x = store.y
    #             buf0.y.dtype = ascir.dtypes.float16""")
