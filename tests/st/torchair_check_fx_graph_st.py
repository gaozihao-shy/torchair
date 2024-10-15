import unittest
import torch
from torch._functorch.aot_autograd import aot_module_simplified
import torchair
from torchair._utils.adjust_implicit_decomposition import adjust_implicit_decomposition


global_graph = None
adjust_implicit_decomposition()


def test_backend(gm: torch.fx.GraphModule, example_inputs):
    def test_compiler(gm, example_inputs):
        print(gm.graph)
        global global_graph
        global_graph = gm.graph
        return gm
    return aot_module_simplified(gm, example_inputs, fw_compiler=test_compiler, bw_compiler=test_compiler)


def check_aten_ir_in_fx(target):
    global global_graph
    for node in global_graph.nodes:
        if node.op in ['call_function']:
            if str(node.target) == target:
                return True
    return False


class TorchairSt(unittest.TestCase):
    def setUp(self):
        global global_graph
        global_graph = None
        return super().setUp()

    def tearDown(self):
        global global_graph
        global_graph = None
        return super().tearDown()

    def test_basic(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2, x3):
                y1 = torch.nn.functional.interpolate(
                    x1, scale_factor=2, mode="nearest")
                y2 = torch.nn.functional.interpolate(
                    x2, scale_factor=2, mode="nearest")
                y3 = torch.nn.functional.interpolate(
                    x3, scale_factor=2, mode="nearest")
                return y1, y2, y3
        model = Model()
        model_static = torch.compile(
            model, backend=test_backend, dynamic=False)
        x1 = torch.randn(2, 2, 2)
        x2 = torch.randn(2, 2, 2, 2)
        x3 = torch.randn(2, 2, 2, 2, 2)
        y1, y2, y3 = model_static(x1, x2, x3)
        self.assertEqual(y1.shape, torch.Size([2, 2, 4]))
        self.assertEqual(y2.shape, torch.Size([2, 2, 4, 4]))
        self.assertEqual(y3.shape, torch.Size([2, 2, 4, 4, 4]))
        self.assertTrue(check_aten_ir_in_fx("aten.upsample_nearest1d.default"))
        self.assertTrue(check_aten_ir_in_fx("aten.upsample_nearest2d.default"))
        self.assertTrue(check_aten_ir_in_fx("aten.upsample_nearest3d.default"))

    def test_dynamic(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x1, x2, x3):
                y1 = torch.nn.functional.interpolate(
                    x1, scale_factor=2, mode="nearest")
                y2 = torch.nn.functional.interpolate(
                    x2, scale_factor=2, mode="nearest")
                y3 = torch.nn.functional.interpolate(
                    x3, scale_factor=2, mode="nearest")
                return y1, y2, y3
        model = Model()
        model_dynamic = torch.compile(
            model, backend=test_backend, dynamic=True)
        x1 = torch.randn(2, 2, 2)
        x2 = torch.randn(2, 2, 2, 2)
        x3 = torch.randn(2, 2, 2, 2, 2)
        y1, y2, y3 = model_dynamic(x1, x2, x3)
        self.assertEqual(y1.shape, torch.Size([2, 2, 4]))
        self.assertEqual(y2.shape, torch.Size([2, 2, 4, 4]))
        self.assertEqual(y3.shape, torch.Size([2, 2, 4, 4, 4]))
        self.assertTrue(check_aten_ir_in_fx("aten.upsample_nearest1d.default"))
        self.assertTrue(check_aten_ir_in_fx("aten.upsample_nearest2d.default"))
        self.assertTrue(check_aten_ir_in_fx("aten.upsample_nearest3d.default"))


if __name__ == '__main__':
    unittest.main()
