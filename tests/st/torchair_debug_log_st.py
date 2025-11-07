import os
import re
import sys
import unittest
import subprocess
import tempfile
import shutil
import contextlib
import torch
import torch._dynamo.config


TORCHAIR_PY_PATTERNS = [
    r"(?i)fx2ge_converter.py",
    r"(?i)npu_fx_compiler.py",
    r"(?i)graph_pass.py"
]
TORCHAIR_CPP_PATTERNS = [
    r"(?i)concrete_graph/session.cpp",
    r"(?i)concrete_graph.cpp",
    r"(?i)executor.cpp"
]


def check_logs(pattern_list: list, logs: str) -> bool:
    for pattern in pattern_list:
        if re.search(pattern, logs):
            return True
    return False


def _safe_remove(path: str):
    """使用 os.remove 安全删除文件（不存在/权限/是目录等情况均忽略）。"""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except IsADirectoryError:
        pass
    except PermissionError:
        pass
    except OSError:
        pass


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


class TestLogDebug(unittest.TestCase):
    _exit_stack: contextlib.ExitStack
    DEBUG_DIR = tempfile.mkdtemp()

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._exit_stack = contextlib.ExitStack()
        if not os.path.exists(cls.DEBUG_DIR):
            cls.DEBUG_DIR = tempfile.mkdtemp()
        cls._exit_stack.enter_context(
            torch._dynamo.config.patch(debug_dir_root=cls.DEBUG_DIR)
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if os.path.exists(cls.DEBUG_DIR):
            shutil.rmtree(cls.DEBUG_DIR)
        cls._exit_stack.close()
    
    def test_input_variable_1(self):
        launcher = (
            "import os; os.environ['TORCH_COMPILE_DEBUG'] = '1'; "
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
        torch_compile_debug_pid_torchair_debuglog_path = os.path.join(debug_dir_output, "torchair", "debug.log")
        self.assertTrue(os.path.exists(torch_compile_debug_pid_torchair_debuglog_path))
        
        with open(torch_compile_debug_pid_torchair_debuglog_path, "r", encoding="utf-8", errors="replace") as log_file:
            log_content = log_file.read()
        self.assertTrue(check_logs(TORCHAIR_PY_PATTERNS, log_content))
        self.assertTrue(check_logs(TORCHAIR_CPP_PATTERNS, log_content))

        self.addCleanup(_safe_remove, torch_compile_debug_pid_torchair_debuglog_path)
        _safe_remove(torch_compile_debug_pid_torchair_debuglog_path)

    def test_no_input(self):
        launcher = (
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
        torch_compile_debug_pid_torchair_path = os.path.join(debug_dir_output, "torchair")
        self.assertFalse(os.path.exists(torch_compile_debug_pid_torchair_path))

    def test_input_variable_true(self):
        launcher = (
            "import os; os.environ['TORCH_COMPILE_DEBUG'] = 'True'; "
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
        torch_compile_debug_pid_torchair_path = os.path.join(debug_dir_output, "torchair")
        self.assertFalse(os.path.exists(torch_compile_debug_pid_torchair_path))

if __name__ == "__main__":
    unittest.main(verbosity=2)