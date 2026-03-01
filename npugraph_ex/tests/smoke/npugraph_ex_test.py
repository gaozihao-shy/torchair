import unittest
import logging

import torch

import torch_npu

from npugraph_ex.core.utils import logger
logger.setLevel(logging.DEBUG)

class NpuGraphExSt(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)

    def test_force_eager(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + x

        model = Model().npu()
        model = torch.compile(model, backend="npugraph_ex", options={"force_eager": True}, fullgraph=True, dynamic=False)
        x = torch.ones(2, 2).npu()
        out = model(x)
        print(out)
        self.assertEqual(out.shape, torch.Size([2, 2]))

    def test_clone_input(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1

        model = Model().npu()
        model = torch.compile(model, backend="npugraph_ex", options={"clone_input": False}, fullgraph=True, dynamic=False)
        x_ = torch.randn([3, 2])
        x = x_.clone()

        # warm up
        model(x_)

        # inference
        with self.assertLogs(logger, level="DEBUG") as cm:
            for _ in range(2):
                output = model(x)

        self.assertTrue(
            any("The current AclGraph needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )


if __name__ == '__main__':
    unittest.main()