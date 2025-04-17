import os
import logging
import unittest
from typing import Set
from contextlib import contextmanager

from npu_extension_for_inductor.npu import NPUKernel
import npu_extension_for_inductor
from torch._inductor.virtualized import V
import torch

logging.basicConfig(level=logging.INFO)


@contextmanager
def test_with_env(**kwargs):
    old_env = {}
    for key, value in kwargs.items():
        old_env[key] = os.getenv(key)
        os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in old_env.items():
            if value is None:
                del os.environ[key]
            else:
                os.environ[key] = value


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
        for i in range(len(actual)):
            if actual[i] != expect[i]:
                self.assertEqual(actual[i].replace('TrueDiv', 'Div').replace('truediv', 'div'),
                                 expect[i].replace('TrueDiv', 'Div').replace('truediv', 'div'))

    def test_softmax_graph(self):
        @torch.compile(dynamic=True)
        def test_softmax(x):
            x = torch.softmax(x, dim=3)
            return x

        with KernelCapture() as kernel_capture:
            x = torch.ones(1, 96, 2048, 128, dtype=torch.float16)
            test_softmax(x)

        self.assertEqual(len(kernel_capture.kernels), 1)
        self.assert_graph_equal(kernel_capture.graph_str(0, "NpuKernel0Graph"),
                                f"""NpuKernel0Graph = ascir.HintGraph('NpuKernel0Graph')
            s0 = NpuKernel0Graph.create_size("s0")
            s1 = NpuKernel0Graph.create_size("s1")
            s2 = NpuKernel0Graph.create_size("s2")
            buf0_z0 = NpuKernel0Graph.create_axis("buf0_z0", s0*s1)
            buf0_z1 = NpuKernel0Graph.create_axis("buf0_z1", s2)
            buf1_z0 = NpuKernel0Graph.create_axis("buf1_z0", s0*s1)
            buf1_z1 = NpuKernel0Graph.create_axis("buf1_z1", s2)
            buf2_z0 = NpuKernel0Graph.create_axis("buf2_z0", s0*s1)
            buf2_z1 = NpuKernel0Graph.create_axis("buf2_z1", s2)
            buf3_z0 = NpuKernel0Graph.create_axis("buf3_z0", s0*s1)
            buf3_z1 = NpuKernel0Graph.create_axis("buf3_z1", s2)
            arg3_1 = ascir.ops.Data('arg3_1', NpuKernel0Graph)
            arg3_1.y.dtype = ascir.dtypes.float16
            load = ascir.ops.Load('load', NpuKernel0Graph)
            load.attr.sched.axis = [buf0_z0, buf0_z1]
            load.x = arg3_1.y
            load.y.axis = [buf0_z0, buf0_z1]
            load.y.strides = [s2, ascir.SizeExpr(1)]
            load.y.size = [s0*s1, s2]
            cast = ascir.ops.Cast('cast', NpuKernel0Graph)
            cast.attr.sched.axis = [buf0_z0, buf0_z1]
            cast.x = load.y
            cast.dst_type = ascir.dtypes.float32
            cast.y.axis = [buf0_z0, buf0_z1]
            cast.y.strides = [s2, ascir.SizeExpr(1)]
            cast.y.size = [s0*s1, s2]
            max = ascir.ops.Max('max', NpuKernel0Graph)
            max.attr.sched.axis = [buf0_z0, buf0_z1]
            max.x = cast.y
            max.attr.hint.compute_type = 'reduce'
            max.y.axis = [buf0_z0, buf0_z1]
            max.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
            max.y.size = [s0*s1, ascir.SizeExpr(1)]
            store = ascir.ops.Store('store', NpuKernel0Graph)
            store.attr.sched.axis = [buf0_z0, buf0_z1]
            store.x = max.y
            store.y.axis = [buf0_z0, buf0_z1]
            store.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
            store.y.size = [s0*s1, ascir.SizeExpr(1)]
            buf0 = ascir.ops.Workspace('buf0', NpuKernel0Graph)
            buf0.x = store.y
            buf0.y.dtype = ascir.dtypes.float32
            load1 = ascir.ops.Load('load1', NpuKernel0Graph)
            load1.attr.sched.axis = [buf1_z0, buf1_z1]
            load1.x = arg3_1.y
            load1.y.axis = [buf1_z0, buf1_z1]
            load1.y.strides = [s2, ascir.SizeExpr(1)]
            load1.y.size = [s0*s1, s2]
            cast1 = ascir.ops.Cast('cast1', NpuKernel0Graph)
            cast1.attr.sched.axis = [buf1_z0, buf1_z1]
            cast1.x = load1.y
            cast1.dst_type = ascir.dtypes.float32
            cast1.y.axis = [buf1_z0, buf1_z1]
            cast1.y.strides = [s2, ascir.SizeExpr(1)]
            cast1.y.size = [s0*s1, s2]
            load2 = ascir.ops.Load('load2', NpuKernel0Graph)
            load2.attr.sched.axis = [buf1_z0, buf1_z1]
            load2.x = buf0.y
            load2.y.axis = [buf1_z0, buf1_z1]
            load2.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
            load2.y.size = [s0*s1, ascir.SizeExpr(1)]
            broadcast = ascir.ops.Broadcast('broadcast', NpuKernel0Graph)
            broadcast.attr.sched.axis = [buf1_z0, buf1_z1]
            broadcast.x = load2.y
            broadcast.y.axis = [buf1_z0, buf1_z1]
            broadcast.y.strides = [s2, ascir.SizeExpr(1)]
            broadcast.y.size = [s0*s1, s2]
            sub = ascir.ops.Sub('sub', NpuKernel0Graph)
            sub.attr.sched.axis = [buf1_z0, buf1_z1]
            sub.x1 = cast1.y
            sub.x2 = broadcast.y
            sub.y.axis = [buf1_z0, buf1_z1]
            sub.y.strides = [s2, ascir.SizeExpr(1)]
            sub.y.size = [s0*s1, s2]
            exp = ascir.ops.Exp('exp', NpuKernel0Graph)
            exp.attr.sched.axis = [buf1_z0, buf1_z1]
            exp.x = sub.y
            exp.y.axis = [buf1_z0, buf1_z1]
            exp.y.strides = [s2, ascir.SizeExpr(1)]
            exp.y.size = [s0*s1, s2]
            store1 = ascir.ops.Store('store1', NpuKernel0Graph)
            store1.attr.sched.axis = [buf1_z0, buf1_z1]
            store1.x = exp.y
            store1.y.axis = [buf1_z0, buf1_z1]
            store1.y.strides = [s2, ascir.SizeExpr(1)]
            store1.y.size = [s0*s1, s2]
            buf1 = ascir.ops.Workspace('buf1', NpuKernel0Graph)
            buf1.x = store1.y
            buf1.y.dtype = ascir.dtypes.float32
            load3 = ascir.ops.Load('load3', NpuKernel0Graph)
            load3.attr.sched.axis = [buf2_z0, buf2_z1]
            load3.x = buf1.y
            load3.y.axis = [buf2_z0, buf2_z1]
            load3.y.strides = [s2, ascir.SizeExpr(1)]
            load3.y.size = [s0*s1, s2]
            sum = ascir.ops.Sum('sum', NpuKernel0Graph)
            sum.attr.sched.axis = [buf2_z0, buf2_z1]
            sum.x = load3.y
            sum.attr.hint.compute_type = 'reduce'
            sum.y.axis = [buf2_z0, buf2_z1]
            sum.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
            sum.y.size = [s0*s1, ascir.SizeExpr(1)]
            store2 = ascir.ops.Store('store2', NpuKernel0Graph)
            store2.attr.sched.axis = [buf2_z0, buf2_z1]
            store2.x = sum.y
            store2.y.axis = [buf2_z0, buf2_z1]
            store2.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
            store2.y.size = [s0*s1, ascir.SizeExpr(1)]
            buf2 = ascir.ops.Workspace('buf2', NpuKernel0Graph)
            buf2.x = store2.y
            buf2.y.dtype = ascir.dtypes.float32
            load4 = ascir.ops.Load('load4', NpuKernel0Graph)
            load4.attr.sched.axis = [buf3_z0, buf3_z1]
            load4.x = buf1.y
            load4.y.axis = [buf3_z0, buf3_z1]
            load4.y.strides = [s2, ascir.SizeExpr(1)]
            load4.y.size = [s0*s1, s2]
            load5 = ascir.ops.Load('load5', NpuKernel0Graph)
            load5.attr.sched.axis = [buf3_z0, buf3_z1]
            load5.x = buf2.y
            load5.y.axis = [buf3_z0, buf3_z1]
            load5.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
            load5.y.size = [s0*s1, ascir.SizeExpr(1)]
            broadcast1 = ascir.ops.Broadcast('broadcast1', NpuKernel0Graph)
            broadcast1.attr.sched.axis = [buf3_z0, buf3_z1]
            broadcast1.x = load5.y
            broadcast1.y.axis = [buf3_z0, buf3_z1]
            broadcast1.y.strides = [s2, ascir.SizeExpr(1)]
            broadcast1.y.size = [s0*s1, s2]
            div = ascir.ops.Div('div', NpuKernel0Graph)
            div.attr.sched.axis = [buf3_z0, buf3_z1]
            div.x1 = load4.y
            div.x2 = broadcast1.y
            div.y.axis = [buf3_z0, buf3_z1]
            div.y.strides = [s2, ascir.SizeExpr(1)]
            div.y.size = [s0*s1, s2]
            cast2 = ascir.ops.Cast('cast2', NpuKernel0Graph)
            cast2.attr.sched.axis = [buf3_z0, buf3_z1]
            cast2.x = div.y
            cast2.dst_type = ascir.dtypes.float16
            cast2.y.axis = [buf3_z0, buf3_z1]
            cast2.y.strides = [s2, ascir.SizeExpr(1)]
            cast2.y.size = [s0*s1, s2]
            store3 = ascir.ops.Store('store3', NpuKernel0Graph)
            store3.attr.sched.axis = [buf3_z0, buf3_z1]
            store3.x = cast2.y
            store3.y.axis = [buf3_z0, buf3_z1]
            store3.y.strides = [s2, ascir.SizeExpr(1)]
            store3.y.size = [s0*s1, s2]
            buf3 = ascir.ops.Output('buf3', NpuKernel0Graph)
            buf3.x = store3.y
            buf3.y.dtype = ascir.dtypes.float16""")


if __name__ == '__main__':
    suite = unittest.TestSuite()

    suite.addTest(BuildGraphTest())

    runner = unittest.TextTestRunner()
    runner.run(suite)
