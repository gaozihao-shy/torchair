import os
import logging
import unittest

import torch

import torch_npu

from torchair_st_utils import capture_logger
from npugraph_ex.core.utils import logger

logger.setLevel(logging.DEBUG)
_get_pool_id = None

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

    def test_capture_and_replay(self):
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

    def test_aclgraph_update(self):
        from npugraph_ex._acl_concrete_graph.acl_graph import _REPLACE_FUNC_MAP, StaticWorkspaceReplaceFunc
        _REPLACE_FUNC_MAP[torch.ops.aten.max_unpool2d.default] = StaticWorkspaceReplaceFunc(
            get_workspace=None,
            out_operator=torch.ops.aten.max_unpool2d.out,
            workspace_keys=[],
            output_keys=["out"],
            updated_param_keys=[],
        )

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y, output_size):
                val = torch.nn.functional.max_unpool2d(x, y, output_size)
                return val.mean()

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        output, indices = torch.nn.functional.max_pool1d(
            torch.randn([1, 1, 4]), 2, stride=2, return_indices=True
        )

        torch._dynamo.mark_static(output)
        torch._dynamo.mark_static(indices)
        model(output, indices, 2)
        model(output, indices, 2)

    def test_aclgraph_custom_update(self):
        from npugraph_ex._acl_concrete_graph.acl_graph import _REPLACE_FUNC_MAP, StaticWorkspaceReplaceFunc
        _REPLACE_FUNC_MAP[torch.ops.custom.custom_infer.default] = StaticWorkspaceReplaceFunc(
            get_workspace=None,
            out_operator=torch.ops.custom.custom_infer.out,
            workspace_keys=[],
            output_keys=["out"],
            updated_param_keys=[],
        )

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y, dim):
                val = torch.ops.custom.custom_infer.default(x, y)
                x2 = x.sqrt()
                val2 = torch.ops.custom.custom_infer.default(x2, y)
                res = torch.cat([val, val2], dim=dim)
                return res

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([2, 3, 4, 5])
        y = torch.randn([2, 3, 4, 5])

        with capture_logger() as stdout:
            model(x, y, 0)
        self.assertTrue("Record all created sym expr and fx node" in stdout.getvalue())

        with capture_logger() as stdout:
            model(x, y, 1)
        self.assertTrue("Record all created sym expr and fx node" in stdout.getvalue())

    def test_capture_and_replay_keep_inference_input_mutations_true(self):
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

    def test_dynamic_sym_in_tensor(self):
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

    def test_dynamic_sym_in_scale_and_tensor(self):
        from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        def get_graph_num(concrete_graph):
            return len(concrete_graph.graph.graph)

        def wrapper_call(func, start_func_num, add_graph_num):
            def wrapper(*args, **kwargs):
                assert len(args) > 0
                graph_num = get_graph_num(args[0])
                assert graph_num == start_func_num, \
                    f"before call, assert graph num failed, expect {start_func_num}, get {graph_num}"

                ret = func(*args, **kwargs)

                graph_num = get_graph_num(args[0])
                assert graph_num == start_func_num + add_graph_num, \
                    f"after call, assert graph num failed, expect {start_func_num + add_graph_num}, get {graph_num}"
                return ret

            return wrapper

        bak_func = AclConcreteGraph.__call__
        AclConcreteGraph.__call__ = wrapper_call(bak_func, 0, 1)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 2)
                self.linear2 = torch.nn.Linear(2, 2)

            def forward(self, x, s):
                ln1 = self.linear1(x)
                ln2 = self.linear2(x)
                return ln1, torch.add(ln2, s)

        model = Model()
        options = {"clone_input": False, "inplace_pass": False, "clone_output": True}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([5, 2])
        scale1 = 4
        torch._dynamo.reset()
        model(x, scale1)

        # no find captured graph, capture another npu graph
        AclConcreteGraph.__call__ = wrapper_call(bak_func, 1, 1)
        with capture_logger() as stdout:
            scale1 = 5
            model(x, scale1)
        captured_output = stdout.getvalue()
        self.assertTrue("After setting to original memory state for fx_graph" in captured_output)
        self.assertTrue("No find captured AclGraph" in captured_output)

        # find captured graph, no need to capture another npu graph
        AclConcreteGraph.__call__ = wrapper_call(bak_func, 2, 0)
        with capture_logger() as stdout:
            scale1 = 4
            model(x, scale1)
        captured_output = stdout.getvalue()
        self.assertTrue("Find captured AclGraph" in captured_output)

        # original fx graph, but no this graph key, need to capture graph
        AclConcreteGraph.__call__ = wrapper_call(bak_func, 2, 1)
        with capture_logger() as stdout:
            scale1 = 4
            x2 = torch.randn([6, 2])
            model(x2, scale1)
        captured_output = stdout.getvalue()
        self.assertTrue("No find captured AclGraph" in captured_output)
        AclConcreteGraph.__call__ = bak_func

        # another fx graph, need to capture graph
        AclConcreteGraph.__call__ = wrapper_call(bak_func, 0, 1)
        torch._dynamo.reset()
        with capture_logger() as stdout:
            scale1 = 5.0
            model(x2, scale1)
        captured_output = stdout.getvalue()
        self.assertTrue("No find captured AclGraph" in captured_output)
        AclConcreteGraph.__call__ = bak_func

    def test_enable_inplace_pass(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                a = x.clone()
                b = a.add(1)
                y.mul_(2)
                return b, y

        model = Model()
        options = {"clone_input": False, "inplace_pass": True, "remove_noop_ops": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([8, 8])
        y = torch.randn([8, 8])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model(x, y)

        self.assertTrue(
            any("call_function[target=torch.ops.aten.add_.Tensor]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.add_.Tensor]' in logs: {cm.output}"
        )

        self.assertTrue(
            any("call_function[target=torch.ops.aten.mul_.Tensor]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.mul_.Tensor]' in logs: {cm.output}"
        )

    def test_disable_inplace_pass_with_slice(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x[:2]
                x.add_(5)
                x.mul_(7)
                return x

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([8, 8])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model(x)

        self.assertTrue(
            any("processing reinplace_input_mutated_ops_pass" in log for log in cm.output),
            f"Expected DEBUG log 'processing reinplace_input_mutated_ops_pass' in logs: {cm.output}"
        )

    def test_disable_reinplace_mutated_input(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                a = x.clone()
                b = a.add(1)
                y.mul(3)
                return b, y

        model = Model()
        options = {"clone_input": False, "inplace_pass": False, "remove_noop_ops": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([8, 8])
        y = torch.randn([8, 8])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model(x, y)

        self.assertTrue(
            any("call_function[target=torch.ops.aten.add_.Tensor]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.add_.Tensor]' "
            f"not found in logs: {cm.output}"
        )

        self.assertFalse(
            any("call_function[target=torch.ops.aten.copy_.default]" in log for log in cm.output),
            f"Expected no DEBUG log 'call_function[target=torch.ops.aten.copy_.default]' "
            f"not found in logs: {cm.output}"
        )

    def test_disable_reinplace_inplaceable_ops(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                x.add_(1)
                return x

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([5, 8])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model(x)

        self.assertTrue(
            any("call_function[target=torch.ops.aten.add_.Tensor]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.add_.Tensor]' "
            f"not found in logs: {cm.output}"
        )

        self.assertTrue(
            any("call_function[target=torch.ops.aten.mul.Tensor]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.mul.Tensor]' "
            f"not found in logs: {cm.output}"
        )

        # cannot erase copy_ node in this case, need ".out" fx pass, should be optimize in the future.
        self.assertTrue(
            any("call_function[target=torch.ops.aten.copy_.default]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.copy_.default]' "
            f"not found in logs: {cm.output}"
        )

    def test_dynamic_output_construct_in_share_memory(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 2)

            def forward(self, input):
                ln1 = self.linear1(input)
                # shape of viewed tensor may be changed after reconstructing outputs
                # will test view of outputs after forward fixing
                return ln1

        torch._dynamo.reset()
        x = torch.randn([4, 2])

        # when only one graph, no need reconstruct
        model1 = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model1 = torch.compile(model1, backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            res1 = model1(x)
        captured_output = stdout.getvalue()
        self.assertTrue("When mempool reuse is enabled in fx_graph" in captured_output)

        # second graph with valid output ref, need reconstruct
        y = torch.randn([5, 2])
        with capture_logger() as stdout:
            res1 = model1(y)
        captured_output = stdout.getvalue()
        self.assertTrue("After reconstructing fx_graph" in captured_output)  # should be true in real env

        # same graph with valid output ref, no need reconstruct
        with capture_logger() as stdout:
            res1 = model1(y)
        captured_output = stdout.getvalue()
        self.assertTrue("no need to reconstruct output tensors for" in captured_output)  # should be true in real env

        # same graph with invalid output ref, need reconstruct
        del res1
        with capture_logger() as stdout:
            res1 = model1(y)
        captured_output = stdout.getvalue()
        self.assertTrue("After reconstructing fx_graph" in captured_output)

    def test_dynamic_disable_mempool_reuse_in_same_fx(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 2)
                self.linear2 = torch.nn.Linear(2, 2)

            def forward(self, input, bias):
                ln1 = self.linear1(input)
                ln2 = self.linear2(input)
                return ln1, torch.add(ln2, bias)

        model = Model()
        options = {"clone_input": False, "inplace_pass": False, "reuse_graph_pool_in_same_fx": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([3, 2])

        torch._dynamo.reset()
        with capture_logger() as stdout:
            model(x, 9.9)
        captured_output = stdout.getvalue()
        self.assertTrue("memory pool reuse is disable" in captured_output)
        self.assertTrue("no mempool reuse in fx_graph" in captured_output)

    def test_dynamic_use_custom_pool(self):
        class Model1(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 2)

            def forward(self, input):
                ln1 = self.linear1(input)
                return ln1

        class Model2(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear2 = torch.nn.Linear(2, 2)

            def forward(self, input):
                ln2 = self.linear2(input)
                return ln2 + 1

        x = torch.randn([3, 2])
        y = torch.randn([4, 2])
        torch._dynamo.reset()

        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph

        def wrapper_call(func):
            def wrapper(*args, **kwargs):
                ret = func(*args, **kwargs)

                assert len(args) > 0
                acl_graph = args[0]
                global _get_pool_id
                _get_pool_id = acl_graph.pool
                return ret

            return wrapper

        AclGraph.__call__ = wrapper_call(AclGraph.__call__)

        # test no set custom pool, check different pool, and reconstruct outputs
        model1 = Model1()
        options = {"clone_input": False, "inplace_pass": False}
        model1 = torch.compile(model1, backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            res = model1(x)
        captured_output = stdout.getvalue()
        self.assertTrue("When mempool reuse is enabled in" in captured_output)

        with capture_logger() as stdout:
            res = model1(y)
        captured_output = stdout.getvalue()
        self.assertTrue("After reconstructing fx_graph" in captured_output)
        pool_id1 = _get_pool_id

        model2 = Model2()
        model2 = torch.compile(model2, backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            res = model2(x)
        captured_output = stdout.getvalue()
        self.assertTrue("When mempool reuse is enabled in" in captured_output)

        with capture_logger() as stdout:
            res = model2(y)
        captured_output = stdout.getvalue()
        self.assertTrue("After reconstructing fx_graph" in captured_output)
        pool_id2 = _get_pool_id

        self.assertTrue(pool_id1 != pool_id2)

        # test set custom pool, check same pool, and no reconstruct outputs
        options["use_graph_pool"] = torch.npu.graph_pool_handle()

        model1 = Model1()
        model1 = torch.compile(model1, backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            res = model1(x)
        captured_output = stdout.getvalue()
        self.assertTrue("no mempool reuse in fx_graph" in captured_output)
        pool_id1 = _get_pool_id

        model2 = Model2()
        model2 = torch.compile(model2, backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            res = model2(x)
        captured_output = stdout.getvalue()
        self.assertTrue("no mempool reuse in fx_graph" in captured_output)
        pool_id2 = _get_pool_id

        self.assertTrue(pool_id1 == pool_id2)

    def test_supported_blocking_env(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + x

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=False)

        os.environ['ASCEND_LAUNCH_BLOCKING'] = '1'
        with capture_logger() as stdout:
            model(torch.randn([4, 2]))
        self.assertIn("Success to capture fx_graph", stdout.getvalue())

        with capture_logger() as stdout:
            model(torch.randn([5, 2]))
        self.assertIn("Success to capture fx_graph", stdout.getvalue())
        os.environ['ASCEND_LAUNCH_BLOCKING'] = '0'

    def test_static_capture_size_limit(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, input):
                return self.linear(input)

        # test use default static_capture_size_limit, and do not fall back to eager
        torch._dynamo.reset()
        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model1 = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            model1(torch.randn([3, 2]))
        self.assertTrue("Success to capture fx_graph" in stdout.getvalue())

        with capture_logger() as stdout:
            model1(torch.randn([4, 2]))
        self.assertTrue("Success to capture fx_graph" in stdout.getvalue())

        with capture_logger() as stdout:
            model1(torch.randn([5, 2]))
        self.assertTrue("Success to capture fx_graph" in stdout.getvalue())

        # test set custom static_capture_size_limit, and fall back to eager
        options["capture_limit"] = 1
        torch._dynamo.reset()
        model1 = torch.compile(Model(), backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            model1(torch.randn([3, 2]))
        self.assertTrue("Success to capture fx_graph" in stdout.getvalue())

        with capture_logger() as stdout:
            model1(torch.randn([4, 2]))
        self.assertTrue("static_capture_size_limit reached" in stdout.getvalue())

        with capture_logger() as stdout:
            model1(torch.randn([3, 2]))
        # fall back to eager no aclgraph log
        self.assertTrue("Find captured AclGraph" not in stdout.getvalue())
        self.assertTrue("Success to capture fx_graph" not in stdout.getvalue())

    def test_recapture_non_mutated_input_with_address_change_and_input_with_no_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + 1

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x_ = torch.randn([3, 2])
        x = x_.clone()

        model(x_)
        with self.assertLogs(logger, level="DEBUG") as cm:
            output = model(x)

        self.assertTrue(
            any("The current AclGraph no needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph no needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

        with capture_logger() as stdout:
            model(x)
        captured_output = stdout.getvalue()
        self.assertTrue("Find captured AclGraph" in captured_output)
        self.assertTrue("The current AclGraph no needs to be recaptured" in captured_output)

    def test_recapture_mutated_input_with_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x_ = torch.randn([3, 2])
        x = x_.clone()
        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x_)
            output = model(x)
        self.assertTrue(
            any("The current AclGraph needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

    def test_recapture_multi_graph_with_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.ones([3, 2])
        y = torch.ones([4, 2])
        z = torch.ones([2, 1])
        x_ = x.clone()

        with capture_logger() as stdout:
            model(x)
            model(y)
            model(z)
        captured_output = stdout.getvalue()
        self.assertTrue("No find captured AclGraph" in captured_output)

        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x_)
        self.assertTrue(
            any("The current AclGraph needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

    def test_recapture_with_parameter_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([3, 2])
        a = torch.ones(2, 2)
        model.linear.weight.data = a
        model(x)

        b = torch.zeros(2, 2)
        model.linear.weight.data = b
        with capture_logger() as stdout:
            model(x)
        captured_output = stdout.getvalue()
        self.assertFalse("The current AclGraph needs to be recaptured" in captured_output)

        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x)
        self.assertTrue(
            any("The current AclGraph no needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph no needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

    def test_recapture_with_parameter_address_change_with_frozen_parameter(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        options = {"frozen_parameter": True, "clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([3, 2])
        a = torch.ones(2, 2)
        model.linear.weight.data = a

        model(x)
        b = torch.zeros(2, 2)
        model.linear.weight.data = b

        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x)
        self.assertTrue(
            any("The current AclGraph no needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph no needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

    def test_multi_mutated_input(self):
        def f(x, out_sin, out_cos):
            return torch.ops.custom.sin_cos_inplace.default(x, out_sin, out_cos)

        x = torch.randn(3)
        sin = torch.randn(3)
        cos = torch.randn(3)
        model = torch.compile(f, backend="npugraph_ex", options={"clone_input": False})
        with self.assertLogs(logger, level="DEBUG") as cm:
            res = model(x, sin, cos)
        self.assertTrue(
            any("call_function[target=torch.ops.custom.sin_cos_inplace.default]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.custom.sin_cos_inplace.default]' in logs: {cm.output}"
        )

    def test_multi_mutated_input_with_view_before(self):
        def f(x, out_sin, out_cos):
            sin_view = out_sin.view(-1, 1)
            y = torch.ops.custom.sin_cos_inplace.default(x, sin_view, out_cos)
            res = out_cos + 1
            return y, res

        x = torch.ones(3)
        sin = torch.ones(3)
        cos = torch.ones(3)
        model = torch.compile(f, backend="npugraph_ex", options={"clone_input": False})
        with self.assertLogs(logger, level="DEBUG") as cm:
            res = model(x, sin, cos)
        self.assertTrue(
            any("reinplace failed" in log for log in cm.output),
            f"Expected DEBUG log 'reinplace failed' in logs: {cm.output}"
        )

    def test_multi_mutated_input_with_view_after(self):
        def f(x, out_sin, out_cos):
            y = torch.ops.custom.sin_cos_inplace.default(x, out_sin, out_cos)
            sin_view = out_sin.view(-1, 1)
            res = sin_view + 1
            return y, res

        x = torch.ones(3)
        sin = torch.ones(3)
        cos = torch.ones(3)
        model = torch.compile(f, backend="npugraph_ex", options={"clone_input": False})
        with self.assertLogs(logger, level="DEBUG") as cm:
            res = model(x, sin, cos)
        self.assertTrue(
            any("call_function[target=torch.ops.custom.sin_cos_inplace.default]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.custom.sin_cos_inplace.default]' in logs: {cm.output}"
        )

    def test_enable_remove_noop_ops_slice_acl(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                slice_x = x[:]
                slice_y = y[:]
                return slice_x + slice_y

        def assert_func(concrete_graph):
            graph_ = concrete_graph.fx_graph.graph
            nodes = graph_.nodes
            has_slice_node = any(node.op == "call_function"
                                 and node.target.overloadpacket == torch.ops.aten.slice for node in nodes)
            assert not has_slice_node

        def wrapper_call(call):
            def wrapper(*args, **kwargs):
                ret = call(*args, **kwargs)
                assert_func(args[0])
                return ret

            return wrapper

        from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        call_bak = AclConcreteGraph.__call__
        AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

        try:
            compiled_model = torch.compile(Model(), backend="npugraph_ex", options={"inplace_pass": False}, dynamic=True)
            x = torch.randn([2, 2], device="npu")
            y = torch.randn([2, 2], device="npu")
            _ = compiled_model(x, y)
        finally:
            AclConcreteGraph.__call__ = call_bak

    def test_enable_remove_noop_ops_and_eliminate_dead_code_acl(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                zeros_tensor = torch.zeros_like(x)
                zeros_copy = zeros_tensor.copy_(x)
                res = zeros_copy + 1
                return res

        def assert_func(concrete_graph):
            graph_ = concrete_graph.fx_graph.graph
            nodes = graph_.nodes
            has_zeros_like_node = any(node.op == "call_function"
                                 and node.target.overloadpacket == torch.ops.aten.zeros_like for node in nodes)
            assert not has_zeros_like_node

        def wrapper_call(call):
            def wrapper(*args, **kwargs):
                ret = call(*args, **kwargs)
                assert_func(args[0])
                return ret

            return wrapper

        from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

        compiled_model = torch.compile(Model(), backend="npugraph_ex", options={"clone_input": False}, dynamic=True)
        compiled_model(x=torch.randn([2, 2]))

    def test_disable_remove_noop_ops_and_eliminate_dead_code_acl(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                zeros_tensor = torch.zeros_like(x)
                zeros_copy = zeros_tensor.copy_(x)
                res = zeros_copy + 2
                return res

        def assert_func(concrete_graph):
            graph_ = concrete_graph.fx_graph.graph
            nodes = graph_.nodes
            has_zeros_like_node = any(node.op == "call_function"
                                and node.target.overloadpacket == torch.ops.aten.zeros_like for node in nodes)
            assert has_zeros_like_node

        def wrapper_call(call):
            def wrapper(*args, **kwargs):
                ret = call(*args, **kwargs)
                assert_func(args[0])
                return ret

            return wrapper

        from npugraph_ex._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

        options = {"clone_input": False, "remove_noop_ops": False}
        compiled_model = torch.compile(Model(), backend="npugraph_ex", options=options, dynamic=True)
        compiled_model(x=torch.randn([2, 2]))

    def test_userinput_construct_in_share_memory_with_parameter_and_mutated(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x, y):
                x.mul_(2)
                x = x @ self.linear(y)
                return x + 1

        torch._dynamo.reset()
        x = torch.ones([3, 2])
        y = torch.ones([4, 2])
        a = torch.ones(2, 2)
        b = torch.zeros(2, 2)
        c = torch.ones([2, 2])
        x_ = x.clone()

        # when only one graph, no need reconstruct
        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        with capture_logger() as stdout:
            model.linear.weight.data = a
            res1 = model(x, c)
        captured_output = stdout.getvalue()
        self.assertTrue("When mempool reuse is enabled in fx_graph" in captured_output)

        # second aclgraph with valid output ref, need reconstruct
        y = torch.randn([5, 2])
        with capture_logger() as stdout:
            res2 = model(y, c)
        captured_output = stdout.getvalue()
        self.assertTrue("After reconstructing fx_graph" in captured_output)

        # same graph with mutated_inputs changed, need to rerecapture
        with capture_logger() as stdout:
            res4 = model(x_, c)
        captured_output = stdout.getvalue()
        self.assertTrue("needs to be recaptured" in captured_output)

        # same graph with parameters changed, do not need to rerecapture
        with capture_logger() as stdout:
            model.linear.weight.data = b
            res5 = model(x_, c)
        captured_output = stdout.getvalue()
        self.assertFalse("needs to be recaptured" in captured_output)

        # deleter res5 to make weakref None
        del res5
        with capture_logger() as stdout:
            res1 = model(x, c)
        captured_output = stdout.getvalue()
        self.assertTrue("needs to be recaptured" in captured_output)

    def test_userinput_construct_in_share_memory_with_frozen_parameter(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        options = {"clone_input": False, "inplace_pass": False, "frozen_parameter": True}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([3, 2])
        a = torch.ones(2, 2)
        model.linear.weight.data = a

        model(x)
        b = torch.zeros(2, 2)
        model.linear.weight.data = b

        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x)
        self.assertTrue(
            any("The current AclGraph no needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph no needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

    def test_userinput_construct_in_share_memory_with_no_frozen_parameter(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([3, 2])
        a = torch.ones(2, 2)
        model.linear.weight.data = a

        model(x)
        b = torch.zeros(2, 2)
        model.linear.weight.data = b

        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x)
        self.assertFalse(
            any("The current AclGraph needs to be recaptured" in log for log in cm.output),
            f"Not Expected DEBUG 'The current AclGraph needs to be recaptured'"
            f"found in logs: {cm.output}"
        )

    def test_not_assert_size_stride_empty_tensor(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x + x
                return x

        model = Model()
        options = {"clone_input": False, "inplace_pass": False}
        model = torch.compile(model, backend="npugraph_ex", options=options, dynamic=True)
        x = torch.randn([0, 512, 1, 64])
        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x)
        self.assertFalse(
            any("assert_size_stride(args[" in log for log in cm.output),
            f"Expect that DEBUG 'assert_size_stride(args['"
            f"not found in logs: {cm.output}"
        )

    def test_capture_and_recapture_cnt(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(32, 32)

            @torch.no_grad()
            def forward(self, x, y):
                z = self.linear(x)
                y.add_(1)
                return z

        from torch._dynamo.utils import counters

        model = Model()
        opt_model = torch.compile(model, backend="npugraph_ex", options={"capture_limit": 3}, dynamic=False)

        # capture graph1
        x1 = torch.randn([10, 32])
        y1 = torch.randn([10, 32])
        with self.assertLogs(logger, level="INFO") as cm:
            opt_model(x1, y1)

        from npugraph_ex.npu_fx_compiler import _GLOBAL_GRAPH_ID as graph_1_id

        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_1_id}"], 1)
        self.assertFalse(
            any(f"For graph graph_{graph_1_id} : the count of captures is" in log for log in cm.output),
            f"Not Expect that DEBUG 'For graph graph_{graph_1_id} : the count of captures is'"
            f"found in logs: {cm.output}"
        )
        self.assertFalse(
            any("[npugraph_ex overhead]" in log for log in cm.output),
            f"Not Expect that DEBUG '[npugraph_ex overhead]'"
            f"found in logs: {cm.output}"
        )

        # dtype changed, capture graph2 with graph_key1
        x2 = torch.randn([20, 32])
        y2 = torch.randn([20, 32])
        with self.assertLogs(logger, level="DEBUG") as cm:
            opt_model(x2, y2)

        from npugraph_ex.npu_fx_compiler import _GLOBAL_GRAPH_ID as graph_2_id

        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_1_id}"], 1)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_2_id}"], 1)

        # weigth data change, capture graph2 with graph_key2
        b = torch.zeros([32,32])
        x3 = torch.randn([20, 32])
        y3 = torch.randn([20, 32])
        opt_model.linear.weight.data = b
        with self.assertLogs(logger, level="DEBUG") as cm:
            opt_model(x3, y3)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_1_id}"], 1)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_2_id}"], 2)

        # mutated input change, recapture graph2 with graph_key2
        x4 = torch.randn([20, 32])
        y4 = torch.randn([20, 32])
        with self.assertLogs(logger, level="DEBUG") as cm:
            opt_model(x4, y4)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_1_id}"], 1)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_2_id}"], 2)
        self.assertEqual(counters["npugraph_ex"][f"recapture_due_to_mutated_input_change_graph_{graph_2_id}"], 1)

        # mutated input change, recapture graph2 with graph_key2 again
        x5 = torch.randn([20, 32])
        y5 = torch.randn([20, 32])
        with self.assertLogs(logger, level="DEBUG") as cm5:
            opt_model(x5, y5)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_1_id}"], 1)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_2_id}"], 2)
        self.assertEqual(counters["npugraph_ex"][f"recapture_due_to_mutated_input_change_graph_{graph_2_id}"], 2)
        self.assertTrue(
            any(f"For graph graph_{graph_2_id} : the count of captures is 2" in log for log in cm5.output),
            f"Expect that DEBUG 'For graph graph_2 : the count of captures is 2'"
            f"not found in logs: {cm5.output}"
        )
        self.assertTrue(
            any("and count of recaptures caused by mutated inputs changed is 2" in log for log in cm5.output),
            f"Expect that DEBUG 'and count of recaptures caused by mutated inputs changed is 2'"
            f"not found in logs: {cm5.output}"
        )
        expected_sequence = [
            "[npugraph_ex overhead] generate graph_key",
            "[npugraph_ex overhead] process input",
            "[npugraph_ex overhead] get updated params"
        ]
        last_pos = -1
        for phrase in expected_sequence:
            found = False
            for i in range(last_pos + 1, len(cm5.output)):
                if phrase in cm.output[i]:
                    last_pos = i
                    found = True
                    break
            self.assertTrue(
                found,
                f"Expected log phrase '{phrase}' not found in correct order. Full logs: {cm5.output}"
            )

        # weigth data change and mutated change, capture graph2 with graph_key3 and recapture, then reach static_capture_size_limit(3)
        b1 = torch.zeros([32, 32])
        x6 = torch.randn([20, 32])
        y6 = torch.randn([20, 32])
        y7 = torch.randn([20, 32])
        opt_model.linear.weight.data = b1
        with self.assertLogs(logger, level="DEBUG") as cm:
            opt_model(x6, y6)
            opt_model(x6, y7)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_1_id}"], 1)
        self.assertEqual(counters["npugraph_ex"][f"captured_graph_{graph_2_id}"], 0)
        self.assertEqual(counters["npugraph_ex"][f"recapture_due_to_mutated_input_change_graph_{graph_2_id}"], 0)

    def test_debug_compare_fx_graphs(self):
        from npugraph_ex import CompilerConfig

        class Network(torch.nn.Module):
            def __init__(self):
                super(Network, self).__init__()
                self.relu = torch.nn.ReLU()

            def forward(self, x, y, z):
                sqrt_01 = torch.sqrt(x)
                softmax_01 = torch.softmax(sqrt_01, dim=-1)
                abs_01 = torch.abs(softmax_01)
                split_01, split_02 = torch.split(abs_01, split_size_or_sections=[6, 6], dim=0)
                matmul_01 = torch.matmul(split_01, y)
                add_01 = torch.add(split_02, matmul_01)
                concat_01 = torch.cat([add_01, z], dim=0)
                relu_01 = self.relu(concat_01)
                transpose_01 = torch.transpose(relu_01, 0, 1)
                return transpose_01

        def parallel_abs_sub_1(gm, example_inputs, config: CompilerConfig):
            fx_graph = gm.graph
            for node in fx_graph.nodes:
                if node.op == "call_function" and node.target == torch.ops.aten.sqrt.default:
                    with fx_graph.inserting_before(node):
                        fx_graph.call_function(torch.ops.air.scope_enter.default, args=(
                            ["_user_stream_label"], ["stream0"]))

                if node.op == "call_function" and node.target == torch.ops.aten.add.Tensor:
                    with fx_graph.inserting_after(node):
                        fx_graph.call_function(
                            torch.ops.air.scope_exit.default, args=())

        def parallel_abs_sub_2(gm, example_inputs, config: CompilerConfig):
            fx_graph = gm.graph
            for node in fx_graph.nodes:
                if node.op == "call_function" and node.target == torch.ops.aten._softmax.default:
                    with fx_graph.inserting_before(node):
                        fx_graph.call_function(torch.ops.air.scope_enter.default, args=(
                            ["_user_stream_label"], ["stream1"]))

                if node.op == "call_function" and node.target == torch.ops.aten.split_with_sizes.default:
                    with fx_graph.inserting_after(node):
                        fx_graph.call_function(torch.ops.air.scope_exit.default, args=())

        input0 = torch.randn(12, 6, dtype=torch.float32)
        input1 = torch.randn(6, 6, dtype=torch.float32)
        input2 = torch.randn(12, 6, dtype=torch.float32)

        npu_mode = Network()
        options = {
            "clone_input": False,
            "post_grad_custom_pre_pass": parallel_abs_sub_1,
            "post_grad_custom_post_pass": parallel_abs_sub_2
        }
        npu_mode = torch.compile(npu_mode, backend="npugraph_ex", options=options, fullgraph=True, dynamic=False)
        with self.assertLogs(logger, level="DEBUG") as cm:
            npu_mode(input0, input1, input2)

        expected_phrases = [
            "After fx graph pass(view_to_reshape) optimization",
            "After fx graph pass(post_grad_custom_pre_pass) optimization",
            "After fx graph pass(recover_view_inplace_pattern) optimization",
            "After fx graph pass(post_grad_custom_post_pass) optimization",
            "After fx graph pass(optimize_noop_ops) optimization",
            "After fx graph pass(apply_pattern_passes) optimization",
            "After fx graph pass(replace_dynamic_workspace_ops) optimization",
            "After fx graph pass(decompose_auto_functionalized) optimization",
            "After fx graph pass(reinplace_inplaceable_ops_pass) optimization",
            "After fx graph pass(reinplace_input_mutated_ops) optimization",
            "After fx graph pass(apply_event_closure_with_multi_stream) optimization",
            "After fx graph pass(apply_event_record) optimization",
            "After fx graph pass(replace_core_limit_nodes) optimization",
            "After fx graph pass(eliminate_dead_code) optimization",
            "After fx graph pass(all npugraph_ex pass) optimization"
        ]

        for phrase in expected_phrases:
            self.assertTrue(any(phrase in log for log in cm.output),
                            f"Expect that DEBUG '{phrase}' not found in logs: {cm.output}"
                            )

        self.assertTrue(any("before 15 nodes, after 26 nodes" in log for log in cm.output),
                        f"Expect that DEBUG 'before 15 nodes, after 26 nodes' not found in logs: {cm.output}"
                        )

        torch._dynamo.reset()
        with self.assertLogs(logger, level="INFO") as cm:
            npu_mode(input0, input1, input2)

        self.assertFalse(any("After fx graph pass(" in log for log in cm.output),
                        f"Not Expect that DEBUG 'After fx graph pass(' found in logs: {cm.output}"
                        )

if __name__ == '__main__':
    unittest.main()