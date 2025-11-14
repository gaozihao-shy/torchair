import os
import re
import sys
import unittest
import subprocess
import tempfile
import shutil
import contextlib
import torch
import torch.nn as nn
import torch._dynamo.config
import dataclasses
from torchair.inference._cache_compiler import CompiledModel, ModelCacheSaver


EXPECTED_FILE_PATTERNS_GE = [
    # model__{id} 相关文件
    "model__{id}/dynamo_out_graph.txt",
    # forward相关文件
    "model__{id}/forward/000_aot_forward_graph.txt",
    "model__{id}/forward/001_aot_forward_graph_after_post_grad_custom_pre_pass.txt",
    "model__{id}/forward/002_aot_forward_graph_after_optimize_noop_ops.txt",
    "model__{id}/forward/003_aot_forward_graph_after_recover_view_inplace_pattern.txt",
    "model__{id}/forward/004_aot_forward_graph_after_optimize_sym_input.txt",
    "model__{id}/forward/005_aot_forward_graph_after_view_to_reshape.txt",
    "model__{id}/forward/006_aot_forward_graph_after_post_grad_custom_post_pass.txt",
    "model__{id}/forward/007_aot_forward_original_ge_graph.pbtxt",
    "model__{id}/forward/008_aot_forward_graph_after_optimize_sym_pack.pbtxt",
    "model__{id}/forward/009_aot_forward_graph_after_remove_dead_data_and_reorder_data_index.pbtxt",
    "model__{id}/forward/010_aot_forward_graph_after_optimize_reference_op_redundant_copy.pbtxt",
    "model__{id}/forward/011_aot_forward_graph_after_mapping_assign_op_to_graph_output.pbtxt",
    "model__{id}/forward/012_aot_forward_graph_after_explicit_order_for_side_effect_nodes.pbtxt",
    "model__{id}/forward/013_aot_forward_graph_after_explicit_order_for_cmo.pbtxt",
    # backward相关文件
    "model__{id}/backward/000_aot_backward_graph.txt",
    "model__{id}/backward/001_aot_backward_graph_after_post_grad_custom_pre_pass.txt",
    "model__{id}/backward/002_aot_backward_graph_after_optimize_noop_ops.txt",
    "model__{id}/backward/003_aot_backward_graph_after_recover_view_inplace_pattern.txt",
    "model__{id}/backward/004_aot_backward_graph_after_optimize_sym_input.txt",
    "model__{id}/backward/005_aot_backward_graph_after_view_to_reshape.txt",
    "model__{id}/backward/006_aot_backward_graph_after_post_grad_custom_post_pass.txt",
    "model__{id}/backward/007_aot_backward_original_ge_graph.pbtxt",
    "model__{id}/backward/008_aot_backward_graph_after_optimize_sym_pack.pbtxt",
    "model__{id}/backward/009_aot_backward_graph_after_remove_dead_data_and_reorder_data_index.pbtxt",
    "model__{id}/backward/010_aot_backward_graph_after_optimize_reference_op_redundant_copy.pbtxt",
    "model__{id}/backward/011_aot_backward_graph_after_mapping_assign_op_to_graph_output.pbtxt",
    "model__{id}/backward/012_aot_backward_graph_after_explicit_order_for_side_effect_nodes.pbtxt",
    "model__{id}/backward/013_aot_backward_graph_after_explicit_order_for_cmo.pbtxt",
    # 根目录日志
    # "debug.log"
]

EXPECTED_FILE_PATTERNS_ACL = [
    # model__{id} 相关文件
    "model__{id}/dynamo_out_graph.txt",
    # forward相关文件
    "model__{id}/forward/000_aot_forward_graph.txt",
    "model__{id}/forward/001_aot_forward_graph_after_post_grad_custom_pre_pass.txt",
    "model__{id}/forward/002_aot_forward_graph_after_optimize_noop_ops.txt",
    "model__{id}/forward/003_aot_forward_graph_after_recover_view_inplace_pattern.txt",
    "model__{id}/forward/004_aot_forward_graph_after_optimize_sym_input.txt",
    "model__{id}/forward/005_aot_forward_graph_after_view_to_reshape.txt",
    "model__{id}/forward/006_aot_forward_graph_after_post_grad_custom_post_pass.txt",
    "model__{id}/forward/007_aot_forward_graph_after_apply_event_closure_with_multi_stream.txt",
    "model__{id}/forward/008_aot_forward_graph_after_apply_event_record.txt",
    "model__{id}/forward/009_aot_forward_graph_after_reinplace_inplaceable_ops_pass.txt",
    "model__{id}/forward/010_aot_forward_graph_after_replace_dynamic_workspace_ops.txt",
    "model__{id}/forward/011_aot_forward_graph_after_reinplace_input_mutated_ops.txt",
    # backward相关文件
    "model__{id}/backward/000_aot_backward_graph.txt",
    "model__{id}/backward/001_aot_backward_graph_after_post_grad_custom_pre_pass.txt",
    "model__{id}/backward/002_aot_backward_graph_after_optimize_noop_ops.txt",
    "model__{id}/backward/003_aot_backward_graph_after_recover_view_inplace_pattern.txt",
    "model__{id}/backward/004_aot_backward_graph_after_optimize_sym_input.txt",
    "model__{id}/backward/005_aot_backward_graph_after_view_to_reshape.txt",
    "model__{id}/backward/006_aot_backward_graph_after_post_grad_custom_post_pass.txt",
    "model__{id}/backward/007_aot_backward_graph_after_apply_event_closure_with_multi_stream.txt",
    "model__{id}/backward/008_aot_backward_graph_after_apply_event_record.txt",
    "model__{id}/backward/009_aot_backward_graph_after_reinplace_inplaceable_ops_pass.txt",
    "model__{id}/backward/010_aot_backward_graph_after_replace_dynamic_workspace_ops.txt",
    "model__{id}/backward/011_aot_backward_graph_after_reinplace_input_mutated_ops.txt",
    # 根目录日志
    # "debug.log"
]

EXPECTED_FILE_PATTERNS_CACHE = [
    # model__{id} 相关文件
    "model__{id}/dynamo_out_graph.txt",
    # forward相关文件
    "model__{id}/forward/000_aot_forward_graph.txt",
    "model__{id}/forward/001_aot_forward_graph_after_post_grad_custom_pre_pass.txt",
    "model__{id}/forward/002_aot_forward_graph_after_optimize_noop_ops.txt",
    "model__{id}/forward/003_aot_forward_graph_after_recover_view_inplace_pattern.txt",
    "model__{id}/forward/004_aot_forward_graph_after_optimize_sym_input.txt",
    "model__{id}/forward/005_aot_forward_graph_after_view_to_reshape.txt",
    "model__{id}/forward/006_aot_forward_graph_after_post_grad_custom_post_pass.txt",
    "model__{id}/forward/007_aot_forward_graph_after_apply_event_closure_with_multi_stream.txt",
    "model__{id}/forward/008_aot_forward_graph_after_apply_event_record.txt",
    "model__{id}/forward/009_aot_forward_graph_after_reinplace_inplaceable_ops_pass.txt",
    "model__{id}/forward/010_aot_forward_graph_after_replace_dynamic_workspace_ops.txt",
    "model__{id}/forward/011_aot_forward_graph_after_reinplace_input_mutated_ops.txt",
    # 根目录日志
    # "debug.log"
]


TORCHAIR_PY_PATTERNS = [
    r"(?i)fx2ge_converter.py",
    r"(?i)npu_fx_compiler.py",
    r"(?i)utils.py"
]
TORCHAIR_CPP_PATTERNS = [
    r"(?i)concrete_graph/session.cpp",
    r"(?i)concrete_graph.cpp",
    r"(?i)executor.cpp"
]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def check_logs(pattern_list: list, logs: str) -> bool:
    for pattern in pattern_list:
        if re.search(pattern, logs):
            return True
    return False


def check_torchair_directory_structure(base_dir: str, file_list: list) -> list:
    missing_files = []
    for rel_path in file_list:
        abs_path = os.path.join(base_dir, rel_path)
        if not os.path.exists(abs_path):
            missing_files.append(abs_path)
    return missing_files


def add_sample():
    import torchair
    from torch._dynamo.utils import get_debug_dir
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)

    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.add(x, y)
    model = Model()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    print(f"get_debug_dir(): {get_debug_dir()}")
    x = torch.randn(2, 2)
    y = torch.randn(2, 2)
    model(x, y)


def add_sample_with_backward_and_post_grad_custom(mode="max-autotune"):
    import torchair
    from torch._dynamo.utils import get_debug_dir
    import torch
    import _privateuse1_backend
    from torchair_st_utils import generate_faked_module
    _privateuse1_backend.register_hook()
    
    class FakeTorchNpu:
        __path__ = []

        def __getattr__(self, item):
            return self

        @staticmethod
        def get_npu_format(*args, **kwargs):
            return 0

        @staticmethod
        def current_device():
            return 0

    def _mock_npu():
        global _initialized
        if _initialized:
            return
        from torchair.core import _npu_graph_executor
        torch.utils.rename_privateuse1_backend("npu")
        torch._register_device_module('npu', generate_faked_module())
        _initialized = True


    @contextlib.contextmanager
    def npu_ctx():
        _mock_npu()
        origin_torch_npu = sys.modules.get('torch_npu', None)
        try:
            sys.modules['torch_npu'] = FakeTorchNpu()
            yield
        finally:
            if origin_torch_npu:
                sys.modules['torch_npu'] = origin_torch_npu


    def npu_tensor(*args, **kwargs):
        _mock_npu()
        t = torch.ones(*args, **kwargs)
        t.is_npu = True
        return t
    
    
    config = torchair.CompilerConfig()
    config.experimental_config.remove_noop_ops = True
    config.mode.value = mode
    def _custom_pre_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
        return None

    def _custom_post_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
        return None
    
    config.post_grad_custom_pre_pass = _custom_pre_fn
    config.post_grad_custom_post_pass = _custom_post_fn
    npu_backend = torchair.get_npu_backend(compiler_config=config)

    class Model(torch.nn.Module):
        def forward(self, x):
            return 2 * x

    model = Model()
    print(f"get_debug_dir(): {get_debug_dir()}")

    with npu_ctx():
        compiled_model = torch.compile(model, backend=npu_backend)
        compiled_model(npu_tensor(10, device='npu'))
        x = torch.randn(10, 10, requires_grad=True)
        out = model(x)
        # loss_fn = nn.MSELoss()
        # target = torch.randn(10, 10, device=device)
        # loss = loss_fn(out, target)
        # loss.backward()
        x = torch.randn(20, 20, requires_grad=True)
        out = model(x)
        # target = torch.randn(20, 20, device=device)
        # loss = loss_fn(out, target)
        # loss.backward()


@dataclasses.dataclass
class InputMeta:
    data: torch.Tensor
    is_prompt: bool


def add_sample_cache(mode="reduce-overhead"):
    import torchair
    from torch._dynamo.utils import get_debug_dir
    config = torchair.CompilerConfig()
    config.experimental_config.remove_noop_ops = True
    config.mode.value = mode
    def _custom_pre_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
        return None

    def _custom_post_fn(gm, example_inputs, compile_config: torchair.CompilerConfig):
        return None
    
    config.post_grad_custom_pre_pass = _custom_pre_fn
    config.post_grad_custom_post_pass = _custom_post_fn

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(2, 1)
            self.linear2 = torch.nn.Linear(2, 1)
            for param in self.parameters():
                torch.nn.init.ones_(param)

            self.cached_prompt = torchair.inference.cache_compile(self.prompt, config=config)
            self.cached_decode = torchair.inference.cache_compile(self.decode, config=config)

        def forward(self, x, y):
            if x.is_prompt:
                return self.cached_prompt(x, y)
            return self.cached_decode(x, y)

        def _forward(self, x, y):
            return self.linear2(x.data) + self.linear2(y[0])

        def prompt(self, x, y):
            return self._forward(x, y)

        def decode(self, x, y):
            return self._forward(x, y)

    model = Model()
    print(f"get_debug_dir(): {get_debug_dir()}")
    prompt_cache_dir = CompiledModel.get_cache_bin(model.prompt, config=config)
    decode_cache_dir = CompiledModel.get_cache_bin(model.decode, config=config)
    ModelCacheSaver.remove_cache(prompt_cache_dir)
    ModelCacheSaver.remove_cache(decode_cache_dir)

    prompt_data = torch.ones(3, 2, requires_grad=True)
    y_data = torch.ones(3, 2, requires_grad=True)
    prompt1 = InputMeta(prompt_data, True), [y_data]
    
    model(*prompt1)  # first enter CacheBackend

class TestLogDebug(unittest.TestCase):
    _exit_stack: contextlib.ExitStack

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._exit_stack = contextlib.ExitStack()

        tmpdir = cls._exit_stack.enter_context(
            tempfile.TemporaryDirectory(prefix="torchair_debug_")
        )
        cls.DEBUG_DIR = tmpdir  
        cls._exit_stack.enter_context(
            torch._dynamo.config.patch(debug_dir_root=cls.DEBUG_DIR)
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._exit_stack.close()
        cls.DEBUG_DIR = None

    def test_torch_compile_ge_debug_is_1(self):
        self.assertIsNotNone(self.DEBUG_DIR)
        launcher = (
            f"import os; import os,sys; sys.path.insert(0, {SCRIPT_DIR!r}); os.environ['TORCH_COMPILE_DEBUG'] = '1'; "
            "import torchair_debug_log_st as m; m.add_sample_with_backward_and_post_grad_custom()"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            cwd=self.DEBUG_DIR,   
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            print(f"debug_dump_subprocess_error: stdout:\n{res.stdout}\nstderr:\n{res.stderr}")

        debug_dir_output = None
        match = re.search(r"get_debug_dir\(\): \s*(\S+)", res.stdout)
        if match:
            debug_dir_output = match.group(1)

        self.assertIsNotNone(debug_dir_output, msg=f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")

        # 1. Verify the existence of the torchair directory
        torchair_root = os.path.join(debug_dir_output, "torchair")
        self.assertTrue(os.path.exists(torchair_root), msg=f"torchair directory does not exist: {torchair_root}")

        # 2. Verify all expected files exist
        expected_files = []
        for id in [0, 1]:
            for template in EXPECTED_FILE_PATTERNS_GE:
                rel_path = template.format(id=id)
                expected_files.append(rel_path)
        missing_files = check_torchair_directory_structure(torchair_root, expected_files)
        self.assertEqual(len(missing_files), 0,
                         msg=f"The following expected files are missing:\n{chr(10).join(missing_files)}")


        # torch_compile_debug_pid_torchair_debuglog_path = os.path.join(
        #     debug_dir_output, "torchair", "debug.log"
        # )
        # self.assertTrue(os.path.exists(torch_compile_debug_pid_torchair_debuglog_path))

        # with open(torch_compile_debug_pid_torchair_debuglog_path, "r", encoding="utf-8", errors="replace") as log_file:
        #     log_content = log_file.read()
        # self.assertTrue(check_logs(TORCHAIR_PY_PATTERNS, log_content))
        # self.assertTrue(check_logs(TORCHAIR_CPP_PATTERNS, log_content))

    def test_torch_compile_acl_debug_is_1(self):
        self.assertIsNotNone(self.DEBUG_DIR)
        launcher = (
            f"import os; import os,sys; sys.path.insert(0, {SCRIPT_DIR!r}); os.environ['TORCH_COMPILE_DEBUG'] = '1'; "
            "import torchair_debug_log_st as m; m.add_sample_with_backward_and_post_grad_custom('reduce-overhead')"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            cwd=self.DEBUG_DIR,   
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        debug_dir_output = None
        match = re.search(r"get_debug_dir\(\): \s*(\S+)", res.stdout)
        if match:
            debug_dir_output = match.group(1)

        self.assertIsNotNone(debug_dir_output, msg=f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")

        # 1. Verify the existence of the torchair directory
        torchair_root = os.path.join(debug_dir_output, "torchair")
        self.assertTrue(os.path.exists(torchair_root), msg=f"torchair directory does not exist: {torchair_root}")

        # 2. Verify all expected files exist
        expected_files = []
        for id in [0, 1]:
            for template in EXPECTED_FILE_PATTERNS_ACL:
                rel_path = template.format(id=id)
                expected_files.append(rel_path)
        missing_files = check_torchair_directory_structure(torchair_root, expected_files)
        self.assertEqual(len(missing_files), 0,
                         msg=f"The following expected files are missing:\n{chr(10).join(missing_files)}")


        # torch_compile_debug_pid_torchair_debuglog_path = os.path.join(
        #     debug_dir_output, "torchair", "debug.log"
        # )
        # self.assertTrue(os.path.exists(torch_compile_debug_pid_torchair_debuglog_path))

        # with open(torch_compile_debug_pid_torchair_debuglog_path, "r", encoding="utf-8", errors="replace") as log_file:
        #     log_content = log_file.read()
        # self.assertTrue(check_logs(TORCHAIR_PY_PATTERNS, log_content))
        # self.assertTrue(check_logs(TORCHAIR_CPP_PATTERNS, log_content))


    def test_torch_cache_compile_debug_is_1(self):
        self.assertIsNotNone(self.DEBUG_DIR)
        launcher = (
            f"import os; import os,sys; sys.path.insert(0, {SCRIPT_DIR!r}); os.environ['TORCH_COMPILE_DEBUG'] = '1'; "
            "import torchair_debug_log_st as m; m.add_sample_cache()"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            cwd=self.DEBUG_DIR,   
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        debug_dir_output = None
        match = re.search(r"get_debug_dir\(\): \s*(\S+)", res.stdout)
        if match:
            debug_dir_output = match.group(1)

        self.assertIsNotNone(debug_dir_output, msg=f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")

        # 1. Verify the existence of the torchair directory
        torchair_root = os.path.join(debug_dir_output, "torchair")
        self.assertTrue(os.path.exists(torchair_root), msg=f"torchair directory does not exist: {torchair_root}")

        # 2. Verify all expected files exist
        expected_files = []
        for template in EXPECTED_FILE_PATTERNS_CACHE:
            rel_path = template.format(id=0)
            expected_files.append(rel_path)
        missing_files = check_torchair_directory_structure(torchair_root, expected_files)
        self.assertEqual(len(missing_files), 0,
                         msg=f"The following expected files are missing:\n{chr(10).join(missing_files)}")


        # torch_compile_debug_pid_torchair_debuglog_path = os.path.join(
        #     debug_dir_output, "torchair", "debug.log"
        # )
        # self.assertTrue(os.path.exists(torch_compile_debug_pid_torchair_debuglog_path))

        # with open(torch_compile_debug_pid_torchair_debuglog_path, "r", encoding="utf-8", errors="replace") as log_file:
        #     log_content = log_file.read()
        # self.assertTrue(check_logs(TORCHAIR_PY_PATTERNS, log_content))
        # self.assertTrue(check_logs(TORCHAIR_CPP_PATTERNS, log_content))
        

    def test_no_input_torch_compile_debug(self):
        self.assertIsNotNone(self.DEBUG_DIR)
        launcher = (
            f"import sys; sys.path.insert(0, {SCRIPT_DIR!r}); "
            "import torchair_debug_log_st as m; m.add_sample()"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            cwd=self.DEBUG_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        debug_dir_output = None
        match = re.search(r"get_debug_dir\(\): \s*(\S+)", res.stdout)
        if match:
            debug_dir_output = match.group(1)

        if debug_dir_output is None:
            expected_torchair_dir = os.path.join(self.DEBUG_DIR, "torch_compile_debug", "torchair")
            self.assertFalse(os.path.exists(expected_torchair_dir))
        else:
            torchair_dir = os.path.join(debug_dir_output, "torchair")
            self.assertFalse(os.path.exists(torchair_dir))

    def test_torch_compile_debug_is_true(self):
        self.assertIsNotNone(self.DEBUG_DIR)
        launcher = (
            f"import os,sys; sys.path.insert(0, {SCRIPT_DIR!r}); "
            "os.environ['TORCH_COMPILE_DEBUG'] = 'True'; "
            "import torchair_debug_log_st as m; m.add_sample()"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            cwd=self.DEBUG_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        debug_dir_output = None
        match = re.search(r"get_debug_dir\(\): \s*(\S+)", res.stdout)
        if match:
            debug_dir_output = match.group(1)

        if debug_dir_output is None:
            expected_torchair_dir = os.path.join(self.DEBUG_DIR, "torch_compile_debug", "torchair")
            self.assertFalse(os.path.exists(expected_torchair_dir))
        else:
            torchair_dir = os.path.join(debug_dir_output, "torchair")
            self.assertFalse(os.path.exists(torchair_dir))


if __name__ == "__main__":
    unittest.main(verbosity=2)
