import dataclasses
import copy
import logging
import os
import unittest
from typing import List
from pathlib import Path

import torch
import torch_npu

from torch._subclasses.fake_tensor import FakeTensorMode

import npugraph_ex
from npugraph_ex._acl_concrete_graph import replace_stream_event
from npugraph_ex.configs.compiler_config import CompilerConfig
from npugraph_ex.configs.npugraphex_config import _process_kwargs_options
from npugraph_ex.core.utils import logger
from npugraph_ex._acl_concrete_graph.static_kernel import static_compile

torch._logging.set_logs(dynamo=logging.INFO)
torch.manual_seed(7)
torch.npu.manual_seed_all(7)
logger.setLevel(logging.DEBUG)

class StreamTest(unittest.TestCase):
    def setUp(self) -> None:
        self.optimize_fx_bak = npugraph_ex.npu_fx_compiler._optimize_fx
        from npugraph_ex._acl_concrete_graph import cat_optimization
        self.optimize_cat_bak = cat_optimization.optimize_cat_with_out_tensor
        if not hasattr(torch.npu, "fake_record_stream"):
            from aclgraph_test import patch_dynamo
            patch_dynamo()
        replace_stream_event.GraphCounter.set_graph_id(-1)
        return super().setUp()

    def tearDown(self) -> None:
        if self.optimize_fx_bak is not None:
            npugraph_ex.npu_fx_compiler._optimize_fx = self.optimize_fx_bak
        if self.optimize_cat_bak is not None:
            from npugraph_ex._acl_concrete_graph import cat_optimization
            cat_optimization.optimize_cat_with_out_tensor = self.optimize_cat_bak
        return super().tearDown()
    
    def test_npu_stream_switch_with_stream_closure(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4):
                s1 = torch.npu.Stream()
                s2 = torch.npu.Stream()
                add_result = torch.add(in1, in2)
                with torch.npu.stream(s1):
                    mm_result1 = torch.mm(in3, in4)
                    with torch.npu.stream(s2):
                        mm_result2 = torch.mm(in3, in4)
                return add_result, mm_result1, mm_result2

        options = {"clone_input": False, "input_inplace_pass": True}
        model = Model()
        opt_model = torch.compile(model, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
        x = torch.randn([3, 3])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            opt_model(x, x, x, x)

        self.assertTrue(
            any("tagged_event_record_default = torch.ops.air.tagged_event_record.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_record_default] "
            f"type[air.tagged_event_record.default]' in logs: {cm.output}")
        self.assertTrue(
            any("tagged_event_wait_default = torch.ops.air.tagged_event_wait.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default] "
            f"type[air.tagged_event_wait.default]' in logs: {cm.output}")

        self.assertTrue(
            any("tagged_event_record_default_1 = torch.ops.air.tagged_event_record.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default_1] "
            f"type[air.tagged_event_wait.default]' in logs: {cm.output}")

        # 两条从流stream分别向主capture流发送record-wait对，以完成event闭环
        # stream tag 2
        self.assertTrue(
            any("tagged_event_wait_default_2 = torch.ops.air.tagged_event_wait.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default_2] "
            "type[air.tagged_event_wait.default]' in logs: {cm.output}")

        # stream tag 1
        self.assertTrue(
            any("tagged_event_wait_default_3 = torch.ops.air.tagged_event_wait.default"
                in log for log in cm.output),
            f"Expected no DEBUG log 'Try to capture node names[tagged_event_wait_default_3] "
            f"type[air.tagged_event_wait.default]' in logs: {cm.output}")

if __name__ == '__main__':
    unittest.main()