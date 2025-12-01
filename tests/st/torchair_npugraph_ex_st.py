import logging

import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import sys
from typing import Tuple
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F
import _privateuse1_backend

import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger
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

    # reinplace
    def test_npugraph_ex_keep_inference_input_mutations_true(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.mul_(2)
                return x + 1
        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=False)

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

    def test_npugraph_ex_enable_inplace_pass_with_multi_stream(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                a = x.clone()
                b = a.add(1)
                with torchair.scope.npu_stream_switch('1', 3):
                    y.mul_(2)
                return b, y

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=False)

        x = torch.randn([8, 8])
        y = torch.randn([8, 8])
        with self.assertLogs(logger, level="DEBUG") as cm, torch.no_grad():
            model(x, y)

        self.assertFalse(
            any("call_function[target=torch.ops.aten.add_.Tensor]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.add_.Tensor]' in logs: {cm.output}"
        )

        self.assertFalse(
            any("call_function[target=torch.ops.aten.mul_.Tensor]" in log for log in cm.output),
            f"Expected DEBUG log 'call_function[target=torch.ops.aten.mul_.Tensor]' in logs: {cm.output}"
        )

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
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"remove_noop_ops": False})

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
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"inplace_pass": False})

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
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"input_inplace_pass": False})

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
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"input_inplace_pass": False, "remove_noop_ops": False})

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
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"inplace_pass": False})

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

    # static kernel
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
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"static_kernel_compile": True})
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

    # enable_pattern_pass  https://gitcode.com/Ascend/torchair/pull/2185/diffs

    # remove_noop_ops

    @unittest.skipIf(torch.__version__ < '2.2.0', "")
    def test_npugraph_ex_enable_remove_noop_ops_slice_acl(self):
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
    def test_npugraph_ex_enable_remove_noop_ops_and_eliminate_dead_code_acl(self):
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

        compiled_model = torch.compile(Model(), backend="npugraph_ex", dynamic=True, options={"inplace_pass": False})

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

        compiled_model = torch.compile(Model(), backend="npugraph_ex", dynamic=True, options={"remove_noop_ops": False})

        compiled_model(x=torch.randn([2, 2]))

    # debug_dump
    @unittest.skipIf(torch.__version__ < "2.6", "")
    def test_npugraph_ex_debug_dump(self):

        # Define templates for ACL mode (without hardcoded indices)
        ACL_COMMON_FILES = [
            "dynamo_out_graph.txt",
        ]

        ACL_FORWARD_STEP_TEMPLATS = [
            "aot_forward_graph.txt",
            "aot_forward_graph_after_optimize_noop_ops.txt",
            "aot_forward_graph_after_recover_view_inplace_pattern.txt",
            "aot_forward_graph_after_optimize_sym_input.txt",
            "aot_forward_graph_after_apply_pattern_passes.txt",
            "aot_forward_graph_after_view_to_reshape.txt",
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
            "aot_backward_graph_after_optimize_noop_ops.txt",
            "aot_backward_graph_after_recover_view_inplace_pattern.txt",
            "aot_backward_graph_after_optimize_sym_input.txt",
            "aot_backward_graph_after_apply_pattern_passes.txt",
            "aot_backward_graph_after_view_to_reshape.txt",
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

            class Model(torch.nn.Module):
                def forward(self, x):
                    return 2 * x

            model = Model()

            compiled_model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"remove_noop_ops": True})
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

    def test_npugraph_ex_unsupported_dump(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x - 1.0

        model = Model()
        model = torch.compile(model, backend="npugraph_ex", dynamic=False, options={"graph_dump_type": "pbtxt"})
        x = torch.randn([3, 2])
        with self.assertRaisesRegex(
                RuntimeError,
                r"Graph dump for aclGraph only support 'py' type, but got: pbtxt"
        ):
            model(x)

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
        model = torch.compile(model, backend="npugraph_ex", options={"graph_dump_type": "py"})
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