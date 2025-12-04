import logging
import os
import sys
from typing import Tuple
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F
import _privateuse1_backend

import torchair
from torchair.core.utils import logger
from torchair.inference._cache_compiler import CompiledModel, ModelCacheSaver
from torchair._acl_concrete_graph.utils import reconstruct_args_kwargs, WeakRef, LazyMessage
from torchair_st_stub_aclgraph_utils import (
    StubNpu,
    patch_ops_npu_module,
    patch_torch_point_npu_module,
    patch_torch_npu_module,
    forbidden_attr,
)
from torchair_st_utils import capture_logger, generate_faked_module


logger.setLevel(logging.DEBUG)


_get_pool_id = None

npu_device = _privateuse1_backend.npu_device()
torch.utils.rename_privateuse1_backend("npu")
torch._register_device_module('npu', generate_faked_module())


### register npu custom ops
def custom_infer_meta(data, other):
    torch._check(data.dim() == 4, lambda: "data rank must be 4")

    out_dim0 = (data.size(0) + 8) // 2
    out_dim1 = (data.size(1) * data.size(1)) // data.size(0)
    out_dim2 = data.size(2) - 1
    out_dim3 = data.size(3)
    tmp_out = torch.empty([out_dim0, out_dim1, out_dim2, out_dim3], dtype=data.dtype, device=data.device)
    return tmp_out


def custom_infer_npu(data, other):
    torch._check(data.dim() == 4, lambda: "data rank must be 4")

    out_dim0 = (data.size(0) + 8) // 2
    out_dim1 = (data.size(1) * data.size(1)) // data.size(0)
    out_dim2 = data.size(2) - 1
    out_dim3 = data.size(3)
    tmp_out = torch.randn([out_dim0, out_dim1, out_dim2, out_dim3], dtype=data.dtype, device=data.device)
    return tmp_out


def custom_infer_out_meta(data, other, *, out):
    return out


### register npu custom ops for testing reinplace fx pass with multiple inplace args
def sin_cos_inplace_meta(x, out_sin, out_cos):
    return torch.empty_like(x)


def sin_cos_inplace(x: torch.Tensor, out_sin: torch.Tensor, out_cos: torch.Tensor) -> torch.Tensor:
    out_sin.sin_()
    out_cos.cos_()
    return x + 1


def sin_cos_functional_meta(x, out_sin, out_cos):
    return torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)


def sin_cos_functional(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sin_clone = sin.clone()
    cos_clone = cos.clone()
    res = torch.ops.custom.sin_cos_inplace(x, sin_clone, cos_clone)
    return res, sin_clone, cos_clone


def custom_infer_out_npu(data, other, *, out):
    out.fill_(1)
    return out


lib = torch.library.Library("custom", "FRAGMENT")

if not hasattr(torch.ops.custom, "custom_infer"):
    lib.define("custom_infer(Tensor data, Tensor other) -> Tensor")
    torch.library.impl(lib, "custom_infer", "Meta")(custom_infer_meta)
    torch.library.impl(lib, "custom_infer", "CompositeExplicitAutograd")(custom_infer_npu)

if not hasattr(torch.ops.custom, "custom_infer.out"):
    lib.define("custom_infer.out(Tensor data, Tensor other, *, Tensor(a!) out) -> Tensor(a!)")
    torch.library.impl(lib, "custom_infer.out", "Meta")(custom_infer_out_meta)
    torch.library.impl(lib, "custom_infer.out", "CompositeExplicitAutograd")(custom_infer_out_npu)

if not hasattr(torch.ops.custom, "sin_cos_inplace"):
    lib.define("sin_cos_inplace(Tensor x, Tensor(a!) out_sin, Tensor(b!) out_cos) -> Tensor")
    torch.library.impl(lib, "sin_cos_inplace", "Meta")(sin_cos_inplace_meta)
    torch.library.impl(lib, "sin_cos_inplace", "CompositeExplicitAutograd")(sin_cos_inplace)
    lib.define("sin_cos_functional(Tensor x, Tensor out_sin, Tensor out_cos) -> (Tensor, Tensor, Tensor)")
    torch.library.impl(lib, "sin_cos_functional", "Meta")(sin_cos_functional_meta)
    torch.library.impl(lib, "sin_cos_functional", "CompositeExplicitAutograd")(sin_cos_functional)

    @torch.library.impl(lib, "sin_cos_inplace", "Functionalize")
    def sin_cos_inplace_(x, sin, cos):
        torch._sync(x)
        torch._sync(sin)
        torch._sync(cos)
        x_wrap = torch._from_functional_tensor(x)
        sin_wrap = torch._from_functional_tensor(sin)
        cos_wrap = torch._from_functional_tensor(cos)
        with torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(torch._C.DispatchKey.Functionalize)
        ):
            res, sin_out, cos_out = torch.ops.custom.sin_cos_functional(x_wrap, sin_wrap, cos_wrap)
        torch._functionalize_replace(sin, sin_out)
        torch._functionalize_replace(cos, cos_out)
        torch._functionalize_commit_update(sin)
        torch._functionalize_commit_update(cos)
        torch._sync(sin)
        torch._sync(cos)
        return res


class AclGraphSt(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)
        self.original_npu_module = None
        self.original_torch_point_npu_module = None
        self.original_torch_npu_module = None
        self.stub_module = StubNpu()

    def setUp(self) -> None:
        self.original_npu_module = patch_ops_npu_module(self.stub_module)
        self.original_torch_point_npu_module = patch_torch_point_npu_module(self.stub_module)
        self.original_torch_npu_module = patch_torch_npu_module(self.stub_module)
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        self.call_bak = AclConcreteGraph.__call__
        return super().setUp()

    def tearDown(self) -> None:
        torch.ops.npu = self.original_npu_module
        torch.npu = self.original_torch_point_npu_module
        sys.modules['torch_npu'] = self.original_torch_npu_module
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = self.call_bak
        return super().tearDown()

    def test_npugraph_ex_capture_and_replay(self):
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

        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False})
        x = torch.randn([3, 2])
        for i in range(2):
            model(x)

    def test_npugraph_ex_keep_inference_input_mutations_true(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1

        model = Model()

        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False})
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


    def test_npugraph_ex_update(self):
        from torchair._acl_concrete_graph.acl_graph import _REPLACE_FUNC_MAP, StaticWorkspaceReplaceFunc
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

        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "inplace_pass": False})
        output, indices = F.max_pool1d(
            torch.randn([1, 1, 4]), 2, stride=2, return_indices=True
        )

        torch._dynamo.mark_static(output)
        torch._dynamo.mark_static(indices)
        model(output, indices, 2)
        model(output, indices, 2)

    def test_npugraph_ex_custom_update(self):
        from torchair._acl_concrete_graph.acl_graph import _REPLACE_FUNC_MAP, StaticWorkspaceReplaceFunc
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

        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "inplace_pass": False})
        x = torch.randn([2, 3, 4, 5])
        y = torch.randn([2, 3, 4, 5])

        with capture_logger() as stdout:
            model(x, y, 0)
        self.assertTrue("Record all created sym expr and fx node" in stdout.getvalue())

        with capture_logger() as stdout:
            model(x, y, 1)
        self.assertTrue("Record all created sym expr and fx node" in stdout.getvalue())

    def test_npugraph_ex_dynamic_sym_in_tensor(self):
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

        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "inplace_pass": False})
        x = torch.randn([4, 3])
        res = model(x)
        first_model_id = id(model)
        x2 = torch.randn([5, 3])
        res = model(x2)
        second_model_id = id(model)
        self.assertTrue(first_model_id == second_model_id)


    def test_npugraph_ex_unsupported_dump(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x - 1.0

        model = Model()

        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False, "graph_dump_type": "pbtxt"})
        x = torch.randn([3, 2])
        with self.assertRaisesRegex(
                RuntimeError,
                r"Graph dump for aclGraph only support 'py' type, but got: pbtxt"
        ):
            model(x)

    def test_npugraph_ex_eager_with_multi_stream_event(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.stream1 = torch.npu.Stream()
                self.stream2 = torch.npu.Stream()
                self.ext_event = torchair.ops.npu_create_tagged_event(tag="33")

            def forward(self, x):
                def branch1(xx):
                    y = xx + 1
                    y = y * y
                    y = y @ y
                    torchair.ops.npu_tagged_event_record(self.ext_event)
                    return y

                def branch2(xx):
                    torchair.ops.npu_tagged_event_wait(self.ext_event)
                    y = xx - 1
                    y = y @ y
                    return y

                with torch.npu.stream(self.stream1):
                    out1 = branch1(x)
                with torch.npu.stream(self.stream2):
                    out2 = branch2(x)
                return out1, out2

        model = Model()
        x = torch.randn([3, 3])
        for _ in range(2):
            model(x)


    def test_npugraph_ex_keep_inference_input_mutations_true_default_enable_inplace_pass(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                a = x.clone()
                b = a.add(1)
                y.mul_(2)
                return b, y

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False, "remove_noop_ops": False})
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

    def test_npugraph_ex_keep_inference_input_mutations_true_disable_inplace_pass_with_slice(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x[:2]
                x.add_(5)
                x.mul_(7)
                return x

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False, "inplace_pass": True})
        x = torch.randn([8, 8])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model(x)

        self.assertTrue(
            any("processing reinplace_input_mutated_ops_pass" in log for log in cm.output),
            f"Expected DEBUG log 'processing reinplace_input_mutated_ops_pass' in logs: {cm.output}"
        )

    def test_npugraph_ex_keep_inference_input_mutations_true_disable_input_inplace_pass_with_slice(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x[:2]
                x.add_(1)
                x.mul_(3)
                return x

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False, "input_inplace_pass": False})
        x = torch.randn([8, 8])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model(x)

        self.assertTrue(
            any("processing reinplace_inplaceable_ops_pass" in log for log in cm.output),
            f"Expected DEBUG log 'processing reinplace_inplaceable_ops_pass' in logs: {cm.output}"
        )

    def test_npugraph_ex_keep_inference_input_mutations_true_disable_input_inplace_pass(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                a = x.clone()
                b = a.add(1)
                y.mul(3)
                return b, y

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False, "input_inplace_pass": False, "remove_noop_ops": False})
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

    def test_npugraph_ex_keep_inference_input_mutations_true_disable_inplace_pass(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                x.add_(1)
                return x

        model = Model()

        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False, "inplace_pass": False})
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


    def test_npugraph_ex_graph_dump_with_py(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + 1

        def get_dumped_py_file_list(dir_path, file_extension='.py'):
            return [i for i in os.listdir(dir_path) if i.startswith('dynamo_o') and i.endswith(f'{file_extension}')]

        for file_name in get_dumped_py_file_list('./'):
            os.remove(os.path.join('./', file_name))

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", options={"clone_input": False, "graph_dump_type": "py"})
        x = torch.randn(2, 2)
        model(x)

        dumped_py_file_list = get_dumped_py_file_list('./')
        dumped_py_file_list.sort(
            key=lambda file_name: os.path.getmtime(os.path.join('./', file_name)))
        assert dumped_py_file_list.__len__() > 0
        file_name = os.path.join('./', dumped_py_file_list[-1])

        with open(file_name, 'r') as f:
            src = f.read()

        self.assertIn("torch.ops.aten.add.Tensor(arg0_1, 1)", src)
        self.assertIn("code: return x + 1", src)

        for file_name in get_dumped_py_file_list('./'):
            os.remove(os.path.join('./', file_name))


    def test_reconstruct_args_kwargs(self):
        def _check_same_tensor_meta(x, y):
            if (list(x.shape) != list(y.shape)) or (
                    x.stride() != y.stride()) or (
                    x.device != y.device):
                return False
            else:
                return True

        def _check_same_list(list_x, list_y):
            if len(list_x) != len(list_y):
                return False

            res = []
            for idx, x_i in enumerate(list_x):
                if isinstance(x_i, torch.Tensor):
                    res.append(_check_same_tensor_meta(x_i, list_y[idx]))
                else:
                    res.append(x_i == list_y[idx])
            return all(res)

        args = [
            torch.randn([2, 3, 4, 5], dtype=torch.float16),
            torch.ones([2, 3, 4]).transpose(0, 1),
            torch.zeros([3, 24])[1:],
        ]

        kwargs = {
            "tag1": torch.randn(3, 4, 5),
            "tag2": [torch.empty([2, 3]), torch.empty([3, 4])],
            "tag3": "tag3_value",
            "tag40": 4,
            "tag41": 4.1,
            "tag42": False,
            "tag5": [2, 3, 4],
            "tag6": (True, 6.0),
            "tag7": (torch.empty([2, 3]), torch.empty([3, 4])),
            "tag8": [[2, 3], torch.empty([3, 4])],
        }

        out_args, out_kwargs = reconstruct_args_kwargs(args, kwargs)
        self.assertTrue(_check_same_list(args, out_args))
        for key in {"tag2", "tag5", "tag6", "tag7", "tag8"}:
            self.assertTrue(_check_same_list(kwargs[key], out_kwargs[key]))
        for key in {"tag1"}:
            self.assertTrue(_check_same_tensor_meta(kwargs[key], out_kwargs[key]))
        for key in {"tag3", "tag40", "tag41", "tag42"}:
            self.assertTrue(kwargs[key] == out_kwargs[key])

    def test_weak_ref(self):
        a = torch.randn(2, 3)
        b = torch.randn(4, 5)
        c = 1.0
        d = ["x", "y", "z"]

        ori_list = [a, b, c, d]
        weak_ref_list = [WeakRef(itr) for itr in ori_list]

        # check weak ref when all objs are alive
        ref_out = [ref() for ref in weak_ref_list]
        for idx, ref_i in enumerate(ref_out):
            if isinstance(ref_i, torch.Tensor):
                cosine_sim_val = F.cosine_similarity(ref_out[idx], ori_list[idx])
                self.assertTrue(cosine_sim_val.min().item() >= 0.9999)
            else:
                self.assertTrue(ref_out[idx] == ori_list[idx])
        del ref_out

        a2 = torch.randn(3, 2)
        ori_list[0] = a2
        weak_ref_list[0].swap_weakref(a2)

        # check weak ref when some weak obj swap
        ref_out = [ref() for ref in weak_ref_list]
        for idx, ref_i in enumerate(ref_out):
            if isinstance(ref_i, torch.Tensor):
                cosine_sim_val = F.cosine_similarity(ref_out[idx], ori_list[idx])
                self.assertTrue(cosine_sim_val.min().item() >= 0.9999)
            else:
                self.assertTrue(ref_out[idx] == ori_list[idx])
        del ref_out

        del a, b, c, d, a2
        del ori_list
        # check weak ref when some all objs are dead
        ref_out = [ref() for ref in weak_ref_list]
        self.assertTrue(ref_out[0] is None)
        self.assertTrue(ref_out[1] is None)
        self.assertTrue(ref_out[2] == 1.0)
        self.assertTrue(ref_out[3] == ["x", "y", "z"])

    def test_lazy_message(self):
        mock_func1 = Mock(return_value="test_func1")
        lazy_message = LazyMessage(mock_func1, "arg1", "arg2")
        logger.debug("Debug message : %s", lazy_message)
        mock_func1.assert_called_once_with("arg1", "arg2")

        mock_func2 = Mock(return_value="test_func2")
        logger.setLevel(logging.INFO)
        lazy_message = LazyMessage(mock_func2, "arg1", "arg2")
        logger.debug("Debug message : %s", lazy_message)
        mock_func2.assert_not_called()

        logger.setLevel(logging.DEBUG)


    def test_npugraph_ex_compile_static_kernel(self):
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
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"clone_input": False, "static_kernel_compile": True})
        x = torch.randn([3, 2])
        from torchair.core import _torchair
        _torchair.GetSocName()
        _torchair.AclopStartDumpArgs(1, "..")
        _torchair.AclopStopDumpArgs(1)

        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model(x)
            except ValueError as e:
                messages = [str(w.message) for w in caught]
                self.assertTrue(
                    any("Starting static kernel compilation" in m for m in messages),
                    f"Expected warning 'Starting static kernel compilation' not found in {messages}"
                )


    def test_npugraph_ex_supported_blocking_env(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + x

        model = torch.compile(Model(), backend="npugraph_ex", dynamic=False, options={"clone_input": False})

        os.environ['ASCEND_LAUNCH_BLOCKING'] = '1'
        with capture_logger() as stdout:
            model(torch.randn([4, 2]))
        self.assertIn("Success to capture fx_graph", stdout.getvalue())

        with capture_logger() as stdout:
            model(torch.randn([5, 2]))
        self.assertIn("Success to capture fx_graph", stdout.getvalue())
        os.environ['ASCEND_LAUNCH_BLOCKING'] = '0'

   
    def test_npugraph_ex_recapture_non_mutated_input_with_address_change_and_input_with_no_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + 1

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "inplace_pass": False})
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

    def test_npugraph_ex_recapture_mutated_input_with_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1

        model = Model()

        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "inplace_pass": False})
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

    def test_npugraph_ex_recapture_multi_graph_with_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"inplace_pass": False, "clone_input": False})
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

    def test_npugraph_ex_recapture_with_parameter_address_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"inplace_pass": False, "clone_input": False})
        x = torch.randn([3, 2])
        a = torch.ones(2, 2)
        model.linear.weight.data = a
        model(x)

        b = torch.zeros(2, 2)
        model.linear.weight.data = b
        with capture_logger() as stdout:
            model(x)
        captured_output = stdout.getvalue()
        self.assertTrue("The current AclGraph needs to be recaptured" in captured_output)

        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x)
        self.assertTrue(
            any("The current AclGraph no needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph no needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

    def test_npugraph_ex_recapture_with_parameter_address_change_with_frozen_parameter(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "inplace_pass": False, "frozen_parameter": True})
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


    def update_inplaceable_npu_ops(self):
        from torchair._acl_concrete_graph.graph_pass import inplaceable_npu_ops, InplaceableNpuOp
        inplaceable_npu_ops.update({
            torch.ops.custom.sin_cos_functional.default: InplaceableNpuOp(
                torch.ops.custom.sin_cos_inplace.default, [1, 2]
            ),
        })

    @unittest.skipIf(torch.__version__ < "2.2", "torch._functionalize_replace is unsupported when torch < 2.2")
    def test_npugraph_ex_multi_mutated_input(self):
        self.update_inplaceable_npu_ops()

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

    @unittest.skipIf(torch.__version__ < "2.2", "torch._functionalize_replace is unsupported when torch < 2.2")
    def test_npugraph_ex_multi_mutated_input_with_view_before(self):
        self.update_inplaceable_npu_ops()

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

    @unittest.skipIf(torch.__version__ < "2.2", "torch._functionalize_replace is unsupported when torch < 2.2")
    def test_npugraph_ex_multi_mutated_input_with_view_after(self):
        self.update_inplaceable_npu_ops()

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

    @unittest.skipIf(torch.__version__ < '2.2.0', "")
    def test_npugraph_ex_enable_remove_noop_ops_slice(self):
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

        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        call_bak = AclConcreteGraph.__call__
        AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

        try:
            compiled_model = torch.compile(Model(), backend="npugraph_ex", dynamic=True, options={"inplace_pass": False})
            _ = compiled_model(x=torch.randn([2, 2]), y=torch.randn([2, 2]))
        finally:
            AclConcreteGraph.__call__ = call_bak

    @unittest.skipIf(torch.__version__ < '2.2.0', "")
    def test_npugraph_ex_enable_remove_noop_ops_and_eliminate_dead_code(self):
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

        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

        compiled_model = torch.compile(Model(), backend="npugraph_ex", dynamic=True, options={"clone_input": False})
        compiled_model(x=torch.randn([2, 2]))

    @unittest.skipIf(torch.__version__ < '2.2.0', "")
    def test_npugraph_ex_disable_remove_noop_ops_and_eliminate_dead_code_acl(self):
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

        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

        compiled_model = torch.compile(Model(), backend="npugraph_ex", dynamic=True, options={"clone_input": False, "remove_noop_ops": False})
        compiled_model(x=torch.randn([2, 2]))

    @unittest.skipIf(torch.__version__ < "2.6", "")
    def test_npugraph_ex_debug_dump(self):

        # Define templates for ACL mode (without hardcoded indices)
        ACL_COMMON_FILES = [
            "dynamo_out_graph.txt",
        ]

        ACL_FORWARD_STEP_TEMPLATS = [
            "aot_forward_graph.txt",
            "aot_forward_graph_after_post_grad_custom_pre_pass.txt",
            "aot_forward_graph_after_optimize_noop_ops.txt",
            "aot_forward_graph_after_recover_view_inplace_pattern.txt",
            "aot_forward_graph_after_optimize_sym_input.txt",
            "aot_forward_graph_after_view_to_reshape.txt",
            "aot_forward_graph_after_post_grad_custom_post_pass.txt",
            "aot_forward_graph_after_apply_event_closure_with_multi_stream.txt",
            "aot_forward_graph_after_apply_event_record.txt",
            "aot_forward_graph_after_eliminate_dead_code.txt",
            "aot_forward_graph_after_reinplace_inplaceable_ops_pass.txt",
            "aot_forward_graph_after_replace_dynamic_workspace_ops.txt",
            "aot_forward_graph_after_reinplace_input_mutated_ops.txt",
            "aot_forward_graph_after_decompose_auto_functionalized.txt",
            "aot_forward_graph_after_replace_core_limit_nodes.txt",
        ]

        ACL_BACKWARD_STEP_TEMPLATES = [
            "aot_backward_graph.txt",
            "aot_backward_graph_after_post_grad_custom_pre_pass.txt",
            "aot_backward_graph_after_optimize_noop_ops.txt",
            "aot_backward_graph_after_recover_view_inplace_pattern.txt",
            "aot_backward_graph_after_optimize_sym_input.txt",
            "aot_backward_graph_after_view_to_reshape.txt",
            "aot_backward_graph_after_post_grad_custom_post_pass.txt",
            "aot_backward_graph_after_apply_event_closure_with_multi_stream.txt",
            "aot_backward_graph_after_apply_event_record.txt",
            "aot_backward_graph_after_eliminate_dead_code.txt",
            "aot_backward_graph_after_reinplace_inplaceable_ops_pass.txt",
            "aot_backward_graph_after_replace_dynamic_workspace_ops.txt",
            "aot_backward_graph_after_reinplace_input_mutated_ops.txt",
            "aot_backward_graph_after_decompose_auto_functionalized.txt",
            "aot_backward_graph_after_replace_core_limit_nodes.txt",
        ]

        # Generate patterns with auto-incremented indics
        def generate_acl_patterns():
            patterns = []
            # Add common files
            for file in ACL_COMMON_FILES:
                patterns.append(f"model__{{id}}/{file}")
            # Add forward files with auto indices
            for idx, template in enumerate(ACL_FORWARD_STEP_TEMPLATS):
                patterns.append(f"model__{{id}}/forward/{idx:03d}_{template}")
            patterns.append(f"model__{{id}}/forward/output_code.py")
            for idx, template in enumerate(ACL_BACKWARD_STEP_TEMPLATES):
                patterns.append(f"model__{{id}}/backward/{idx:03d}_{template}")
            patterns.append(f"model__{{id}}/backward/output_code.py")
            return patterns

        EXPECTED_FILE_PATTERNS_ACL = generate_acl_patterns()


        from torch._dynamo.utils import get_debug_dir
        import tempfile

        with tempfile.TemporaryDirectory(prefix="torchair_debug_") as tmpdir:
            DEBUG_DIR = tmpdir
            torch._dynamo.config.patch(debug_dir_root=DEBUG_DIR)
            self.assertIsNotNone(DEBUG_DIR)
            os.environ['TORCH_COMPILE_DEBUG'] = '1'

            def _custom_pre_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
                return None

            def _custom_post_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
                return None

            class Model(torch.nn.Module):
                def forward(self, x):
                    return 2 * x

            model = Model()
            compiled_model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"remove_noop_ops": True, "post_grad_custom_pre_pass": _custom_pre_fn, "post_grad_custom_post_pass": _custom_post_fn})
            x = torch.randn(10, 10, requires_grad=True)
            out = compiled_model(x)
            loss_fn = torch.nn.MSELoss()
            target = torch.randn(10, 10)
            loss = loss_fn(out, target)
            loss.backward()

            debug_dir_output = get_debug_dir()
            # 1. Verify the existence of the torchair directory
            torchair_root = os.path.join(debug_dir_output, "torchair")
            self.assertTrue(os.path.exists(torchair_root), msg=f"torchair directory does not exist: {torchair_root}")

            # 2. Verify all expected files exist
            expected_files = []
            for template in EXPECTED_FILE_PATTERNS_ACL:
                rel_path = template.format(id=0)
                expected_files.append(rel_path)

            def check_torchair_directory_structure(base_dir: str, file_list: list) -> list:
                missing_files = []
                for rel_path in file_list:
                    abs_path = os.path.join(base_dir, rel_path)
                    if not os.path.exists(abs_path):
                        missing_files.append(abs_path)
                return missing_files
            missing_files = check_torchair_directory_structure(torchair_root, expected_files)
            self.assertFalse(missing_files, msg=f"Missing files: {', '.join(missing_files)}")

            # Check file count to ensure no extra files
            expected_count = len(EXPECTED_FILE_PATTERNS_ACL)
            actual_count = 0
            for root, _, files in os.walk(torchair_root):
                actual_count += len(files)
            self.assertEqual(
                actual_count,
                expected_count,
                msg=f"File count mismatch: expected {expected_count} files, got {actual_count} files"
            )

    @unittest.skipIf(torch.__version__ > "2.2", "")
    def test_npugraph_ex_debug_dump_low_version(self):

        # Define templates for ACL mode (without hardcoded indices)
        ACL_COMMON_FILES = [
            "dynamo_out_graph.txt",
        ]

        ACL_FORWARD_STEP_TEMPLATS = [
            "aot_forward_graph.txt",
            "aot_forward_graph_after_post_grad_custom_pre_pass.txt",
            "aot_forward_graph_after_optimize_noop_ops.txt",
            "aot_forward_graph_after_recover_view_inplace_pattern.txt",
            "aot_forward_graph_after_optimize_sym_input.txt",
            "aot_forward_graph_after_apply_pattern_passes.txt",
            "aot_forward_graph_after_view_to_reshape.txt",
            "aot_forward_graph_after_post_grad_custom_post_pass.txt",
            "aot_forward_graph_after_apply_event_closure_with_multi_stream.txt",
            "aot_forward_graph_after_apply_event_record.txt",
            "aot_forward_graph_after_eliminate_dead_code.txt",
            "aot_forward_graph_after_replace_dynamic_workspace_ops.txt",
            "aot_forward_graph_after_reinplace_input_mutated_ops.txt",
            "aot_forward_graph_after_replace_core_limit_nodes.txt",
        ]

        ACL_BACKWARD_STEP_TEMPLATES = [
            "aot_backward_graph.txt",
            "aot_backward_graph_after_post_grad_custom_pre_pass.txt",
            "aot_backward_graph_after_optimize_noop_ops.txt",
            "aot_backward_graph_after_recover_view_inplace_pattern.txt",
            "aot_backward_graph_after_optimize_sym_input.txt",
            "aot_backward_graph_after_apply_pattern_passes.txt",
            "aot_backward_graph_after_view_to_reshape.txt",
            "aot_backward_graph_after_post_grad_custom_post_pass.txt",
            "aot_backward_graph_after_apply_event_closure_with_multi_stream.txt",
            "aot_backward_graph_after_apply_event_record.txt",
            "aot_backward_graph_after_eliminate_dead_code.txt",
            "aot_backward_graph_after_replace_dynamic_workspace_ops.txt",
            "aot_backward_graph_after_reinplace_input_mutated_ops.txt",
            "aot_backward_graph_after_replace_core_limit_nodes.txt",
        ]

        # Generate patterns with auto-incremented indics
        def generate_acl_patterns():
            patterns = []
            # Add common files
            for file in ACL_COMMON_FILES:
                patterns.append(f"model__{{id}}/{file}")
            # Add forward files with auto indices
            for idx, template in enumerate(ACL_FORWARD_STEP_TEMPLATS):
                patterns.append(f"model__{{id}}/forward/{idx:03d}_{template}")
            patterns.append(f"model__{{id}}/forward/output_code.py")
            for idx, template in enumerate(ACL_BACKWARD_STEP_TEMPLATES):
                patterns.append(f"model__{{id}}/backward/{idx:03d}_{template}")
            patterns.append(f"model__{{id}}/backward/output_code.py")
            return patterns

        EXPECTED_FILE_PATTERNS_ACL = generate_acl_patterns()


        from torch._dynamo.utils import get_debug_dir
        import tempfile

        with tempfile.TemporaryDirectory(prefix="torchair_debug_") as tmpdir:
            DEBUG_DIR = tmpdir
            torch._dynamo.config.patch(debug_dir_root=DEBUG_DIR)
            self.assertIsNotNone(DEBUG_DIR)
            os.environ['TORCH_COMPILE_DEBUG'] = '1'

            def _custom_pre_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
                return None

            def _custom_post_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
                return None

            class Model(torch.nn.Module):
                def forward(self, x):
                    return 2 * x

            model = Model()
            compiled_model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"remove_noop_ops": True, "clone_input": False, "inplace_pass": False, "post_grad_custom_pre_pass": _custom_pre_fn, "post_grad_custom_post_pass": _custom_post_fn})
            x = torch.randn(10, 10, requires_grad=True)
            out = compiled_model(x)
            loss_fn = torch.nn.MSELoss()
            target = torch.randn(10, 10)
            loss = loss_fn(out, target)
            loss.backward()

            debug_dir_output = get_debug_dir()
            # 1. Verify the existence of the torchair directory
            torchair_root = os.path.join(debug_dir_output, "torchair")
            self.assertTrue(os.path.exists(torchair_root), msg=f"torchair directory does not exist: {torchair_root}")

            # 2. Verify all expected files exist
            expected_files = []
            for template in EXPECTED_FILE_PATTERNS_ACL:
                rel_path = template.format(id=0)
                expected_files.append(rel_path)

            def check_torchair_directory_structure(base_dir: str, file_list: list) -> list:
                missing_files = []
                for rel_path in file_list:
                    abs_path = os.path.join(base_dir, rel_path)
                    if not os.path.exists(abs_path):
                        missing_files.append(abs_path)
                return missing_files
            missing_files = check_torchair_directory_structure(torchair_root, expected_files)
            self.assertFalse(missing_files, msg=f"Missing files: {', '.join(missing_files)}")

            # Check file count to ensure no extra files
            expected_count = len(EXPECTED_FILE_PATTERNS_ACL)
            actual_count = 0
            for root, _, files in os.walk(torchair_root):
                actual_count += len(files)
            self.assertEqual(
                actual_count,
                expected_count,
                msg=f"File count mismatch: expected {expected_count} files, got {actual_count} files"
            )

    def test_npugraph_ex_limit_core_num(self):
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph

        class Model1(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4):
                add_result = torch.add(in1, in2)
                with torchair.scope.limit_core_num(2, 4):
                    mm_result1 = torch.mm(in3, in4)
                    with torchair.scope.limit_core_num(12, 24):
                        mm_result2 = torch.mm(in3, in4)
                return add_result, mm_result1, mm_result2

        class Model2(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4):
                add_result = torch.add(in1, in2)
                with torchair.scope.limit_core_num(2, 4):
                    mm_result1 = torch.mm(in3, in4)
                    with torchair.scope.npu_stream_switch('1', 3):
                        mm_result2 = torch.mm(in3, in4)
                return add_result, mm_result1, mm_result2

        class Model3(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, in1, in2, in3, in4):
                add_result = torch.add(in1, in2)
                with torchair.scope.limit_core_num(2, 4):
                    mm_result1 = torch.mm(in3, in4)
                    with torchair.scope.super_kernel('1', '2'):
                        mm_result2 = torch.mm(in3, in4)
                return add_result, mm_result1, mm_result2

        def check_graph(concrete_graph):
            scope_enter_count = 0
            set_stream_count = 0
            get_stream_count = 0
            for node in concrete_graph.fx_graph.graph.nodes:
                if str(node.target) == "air.scope_enter.default":
                    scope_enter_count += 1

                if str(node.target) == "air.scope_exit.default":
                    scope_enter_count -= 1
                if "function get_stream_limit" in str(node.target):
                    assert "function current_stream" in str(node.prev.target)
                    assert str(node.next.target) == str(node.next.next.target)
                    assert "function set_stream_limit" in str(node.next.next.next.target)
                    get_stream_count += 1
                if "function set_stream_limit" in str(node.target):
                    set_stream_count += 1

            assert scope_enter_count == 0, f"expect scope enter should match with scope exit, but got unmatched"
            assert set_stream_count == 2 * get_stream_count

        def wrapper_call(call):
            def wrapper(*args, **kwargs):
                assert len(args) >= 3
                ret = call(*args, **kwargs)
                check_graph(args[0])
                return ret

            return wrapper

        AclConcreteGraph.__call__ = wrapper_call(AclConcreteGraph.__call__)

        x = torch.randn([3, 3])
        y = torch.randn([3, 3])
        z = torch.randn([3, 3])
        w = torch.randn([3, 3])

        model1 = Model1()
        model1 = torch.compile(model1, backend="npugraph_ex", fullgraph=True, dynamic=False, options={"clone_input": False})
        with capture_logger() as stdout:
            try:
                model1(x, y, z, w)
            except Exception:
                pass
        self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())
        self.assertTrue("Codegen for graph" in stdout.getvalue())
        
        model2 = Model2()
        model2 = torch.compile(model2, backend="npugraph_ex", fullgraph=True, dynamic=False, options={"clone_input": False})
        with capture_logger() as stdout:
            try:
                model2(x, y, z, w)
            except Exception:
                pass
        self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())
        self.assertTrue("Codegen for graph" in stdout.getvalue())
        
        model3 = Model3()
        model3 = torch.compile(model3, backend="npugraph_ex", fullgraph=True, dynamic=False, options={"clone_input": False})
        with capture_logger() as stdout:
            try:
                model3(x, y, z, w)
            except Exception:
                pass
        self.assertTrue("current_stream = torchair_st_stub_aclgraph_utils_current_stream()" in stdout.getvalue())
        self.assertTrue("Codegen for graph" in stdout.getvalue())


    def test_npugraph_ex_userinput_construct_in_share_memory_with_frozen_parameter(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "frozen_parameter": True, "inplace_pass": False})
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

    def test_npugraph_ex_userinput_construct_in_share_memory_with_no_frozen_parameter(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=True, options={"clone_input": False, "inplace_pass": False})
        x = torch.randn([3, 2])
        a = torch.ones(2, 2)
        model.linear.weight.data = a

        model(x)
        b = torch.zeros(2, 2)
        model.linear.weight.data = b

        with self.assertLogs(logger, level="DEBUG") as cm:
            model(x)
        self.assertTrue(
            any("The current AclGraph needs to be recaptured" in log for log in cm.output),
            f"Expected DEBUG 'The current AclGraph needs to be recaptured'"
            f"not found in logs: {cm.output}"
        )

    def test_npugraph_ex_eager_mode_dynamic_false(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(2, 2)
                self.linear2 = torch.nn.Linear(2, 2)

            def forward(self, x):
                ln1 = self.linear1(x)
                ln2 = self.linear2(x)
                if x.sum() < 0:
                    return ln1 + ln2 + 1
                else:
                    return ln1 + ln2 - 1
        model = Model()
        compiled_model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"force_eager": True})

        x = torch.randn([3, 2])
        with torch.no_grad():
            original_output = model(x)
        compile_output = compiled_model(x)
        self.assertTrue(torch.allclose(original_output, compile_output.cpu()))



if __name__ == '__main__':
    unittest.main()