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
    r"(?i)utils.py"
]
TORCHAIR_CPP_PATTERNS = [
    r"(?i)concrete_graph/session.cpp",
    r"(?i)concrete_graph.cpp",
    r"(?i)executor.cpp"
]
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _safe_remove(path: str) -> bool:
    try:
        os.remove(path)  
        return True
    except FileNotFoundError:
        return False
    except IsADirectoryError:
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return False
        except PermissionError:
            try:
                os.chmod(path, 0o700)
                shutil.rmtree(path, ignore_errors=True)
                return True
            except Exception:
                return False
        except Exception:
            return False
    except PermissionError:
        try:
            os.chmod(path, 0o600)
            os.remove(path)
            return True
        except Exception:
            return False
    except Exception:
        return False


def check_logs(pattern_list: list, logs: str) -> bool:
    for pattern in pattern_list:
        if re.search(pattern, logs):
            return True
    return False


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

    def test_input_variable_1(self):
        self.assertIsNotNone(self.DEBUG_DIR)
        launcher = (
            f"import os; import os,sys; sys.path.insert(0, {SCRIPT_DIR!r}); os.environ['TORCH_COMPILE_DEBUG'] = '1'; "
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

        self.assertIsNotNone(debug_dir_output, msg=f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")

        torch_compile_debug_pid_torchair_debuglog_path = os.path.join(
            debug_dir_output, "torchair", "debug.log"
        )
        self.assertTrue(os.path.exists(torch_compile_debug_pid_torchair_debuglog_path))

        with open(torch_compile_debug_pid_torchair_debuglog_path, "r", encoding="utf-8", errors="replace") as log_file:
            log_content = log_file.read()
        self.assertTrue(check_logs(TORCHAIR_PY_PATTERNS, log_content))
        self.assertTrue(check_logs(TORCHAIR_CPP_PATTERNS, log_content))

        self.addCleanup(_safe_remove, torch_compile_debug_pid_torchair_debuglog_path)

    def test_no_input(self):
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

    def test_input_variable_true(self):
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
