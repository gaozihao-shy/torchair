import unittest
import logging

import torch
import torch.nn.functional as F
from torch._dynamo.testing import same

import torch_npu
from torchair_st_utils import capture_logger
from npugraph_ex.core.utils import logger
logger.setLevel(logging.DEBUG)

class NpuGraphExTest(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)

    def test_force_eager(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + x

        model = Model()
        options = {"force_eager": True}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
        x = torch.ones(2, 2)
        out = model(x)
        print(out)
        self.assertEqual(out[0, 0].item(), 2)

    def test_aclgraph_capture_and_replay(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 2)
                self.linear2 = torch.nn.Linear(2, 2)

            def forward(self, x):
                ln1 = self.linear1(x)
                ln2 = self.linear2(x)
                return ln1 + ln2

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}

        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
        x = torch.randn([3, 2])
        for i in range(2):
            model(x)

    def test_clone_input(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1

        model = Model()
        options = {"clone_input": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)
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

    def test_aclgraph_dynamic_sym_in_tensor(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(3, 3)
                self.linear2 = torch.nn.Linear(3, 3)

            def forward(self, input):
                ln1 = self.linear1(input)
                ln2 = self.linear2(input)
                return ln1 + ln2

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([4, 3])
        res = model(x)
        first_model_id = id(model)
        x2 = torch.randn([5, 3])
        res = model(x2)
        second_model_id = id(model)
        self.assertTrue(first_model_id == second_model_id)


if __name__ == '__main__':
    unittest.main()