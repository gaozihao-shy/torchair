import math
import os
import shutil
import sys
import contextlib
import unittest

import torch
import torchair
import logging
from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph

torchair.logger.setLevel(logging.DEBUG)

config = torchair.CompilerConfig()
config.debug.graph_dump.type = "pbtxt"
npu_backend = torchair.get_npu_backend(compiler_config=config)

### register npu device
from torchair_st_utils import capture_logger, generate_faked_module
import _privateuse1_backend

npu_device = _privateuse1_backend.npu_device()
torch.utils.rename_privateuse1_backend("npu")
torch._register_device_module('npu', generate_faked_module())


def stub_call(self, *args, **kwargs):
    return [torch.tensor(1.0), ]


### register npu custom ops
def scatter_update_meta(self, indices, updates, axis):
    return torch.empty_like(self)


def scatter_update__meta(self, indices, updates, axis):
    return self


lib = torch.library.Library("npu", "FRAGMENT")

if not hasattr(torch.ops.npu, "scatter_update"):
    lib.define("scatter_update(Tensor data, Tensor indices, Tensor updates, int axis) -> Tensor")
    torch.library.impl(lib, "scatter_update", "Meta")(scatter_update_meta)

if not hasattr(torch.ops.npu, "scatter_update_"):
    lib.define("scatter_update_(Tensor(a!) data, Tensor indices, Tensor updates, int axis) -> Tensor(a!)")
    torch.library.impl(lib, "scatter_update_", "Meta")(scatter_update__meta)


### register add_ converter
@torchair.register_fx_node_ge_converter(torch.ops.aten.add_.Tensor)
def conveter_aten_add_Tensor(self, other, *, alpha=1, meta_outputs=None):
    return torchair.ge.custom_op('Add',
                                 inputs={'x1': self, 'x2': other},
                                 outputs=['y'])


class TorchairFXPassSt(unittest.TestCase):
    def setUp(self) -> None:
        self.call_bak = GeConcreteGraph.__call__
        return super().setUp()

    def tearDown(self) -> None:
        GeConcreteGraph.__call__ = self.call_bak
        return super().tearDown()

    def test_view_copy_not_inplace(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, data, indices, updates, axis=-2):
                view_1 = torch.ops.aten.view.default(data, [2, -1, 4, 16])
                view_2 = torch.ops.aten.view.default(updates, [2, -1, 1, 16])
                scatter_update_1 = torch.ops.npu.scatter_update.default(view_1, indices, view_2, axis=axis)
                view_3 = torch.ops.aten.view.default(scatter_update_1, [-1, 4, 16])
                view_4 = torch.ops.aten.view.default(view_3, [2, -1, 4, 16])
                add_1 = torch.ops.aten.add.Tensor(view_4, view_2)
                copy_ = torch.ops.aten.copy_(data, view_3)
                return add_1

        npu_config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = Model()
        model_dynamic = torch.compile(model, backend=npu_backend, dynamic=True)

        data = torch.randn([2 * 8, 4, 16]).to(npu_device)
        updates = torch.randn([2 * 8, 1, 16]).to(npu_device)
        indices = torch.ones([2], dtype=torch.int64).to(npu_device)

        bak_call = GeConcreteGraph.__call__
        GeConcreteGraph.__call__ = stub_call
        with capture_logger() as stdout:
            res = model_dynamic(data, indices, updates)
        GeConcreteGraph.__call__ = bak_call
        captured_output = stdout.getvalue()
        self.assertTrue("In fx_graph, find 0 matched patterns" in captured_output)

    def test_view_add_inplace(self):
        from torchair._fx_pass import _INPLACE_OPS_MAP, InplaceOpInfo
        _INPLACE_OPS_MAP.update({
            torch.ops.aten.add.Tensor: InplaceOpInfo(
                inplace_op=torch.ops.aten.add_.Tensor,
                output_to_ref_input_idx_mapping={0: 0})
        })

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, data, updates):
                view_1 = torch.ops.aten.view.default(data, [2, -1, 4, 16])
                view_2 = torch.ops.aten.view.default(updates, [2, -1, 1, 16])
                scatter_update_1 = torch.ops.aten.add_.Tensor(view_1, view_2)
                view_3 = torch.ops.aten.view.default(scatter_update_1, [-1, 4, 16])
                view_4 = torch.ops.aten.view.default(view_3, [2, -1, 4, 16])
                add_1 = torch.ops.aten.sqrt.default(view_4)
                return add_1

        npu_config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=npu_config)
        model = Model()
        model_dynamic = torch.compile(model, backend=npu_backend, dynamic=True)

        data = torch.randn([2 * 8, 4, 16]).to(npu_device)
        updates = torch.randn([2 * 8, 1, 16]).to(npu_device)

        bak_call = GeConcreteGraph.__call__
        GeConcreteGraph.__call__ = stub_call
        with capture_logger() as stdout:
            res = model_dynamic(data, updates)
        GeConcreteGraph.__call__ = bak_call
        captured_output = stdout.getvalue()
        self.assertTrue("Replace non_inplace node add by inserting new inplace node add_" in captured_output)


if __name__ == '__main__':
    unittest.main()
