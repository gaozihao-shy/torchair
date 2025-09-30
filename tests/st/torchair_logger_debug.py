import io
import re
import sys
import unittest
import subprocess

PYTORCH_PATTERNS = [
    r"(?i)torch._dynama.symbolic_convert", 
    r"(?i)torch._dynama.variables.builder", 
    r"(?i)torch._dynama.output_graph.__graph_code"
]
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

def add_sample():
    import torch
    import torchair
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.add(x, y)
    model = Model()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    x = torch.randn(2, 2)
    y = torch.randn(2, 2)
    model(x, y)

def capture_debug_logs():
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    
    try:
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture
        add_sample()
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
    
    debug_stdout = stdout_capture.getvalue()
    debug_stderr = stderr_capture.getvalue()
    return debug_stdout, debug_stderr

class TestLogDebug(unittest.TestCase):
    def test_input_variable_1(self):
        launcher = (
            "import os; os.environ['TORCH_COMPILE_DEBUG'] = '1'; import torchair_logger_debug as m; m.add_sample()"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        logs = res.stdout + res.stderr
        self.assertTrue(check_logs(PYTORCH_PATTERNS, logs))
        self.assertTrue(check_logs(TORCHAIR_PY_PATTERNS, logs))
        self.assertTrue(check_logs(TORCHAIR_CPP_PATTERNS, logs))

    def test_no_input(self):
        launcher = (
            "import torchair_logger_debug as m; m.add_sample()"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        logs = res.stdout + res.stderr
        self.assertFalse(check_logs(PYTORCH_PATTERNS, logs))
        self.assertFalse(check_logs(TORCHAIR_PY_PATTERNS, logs))
        self.assertFalse(check_logs(TORCHAIR_CPP_PATTERNS, logs))

    def test_input_variable_true(self):
        launcher = (
            "import os; os.environ['TORCH_COMPILE_DEBUG'] = 'True'; import torchair_logger_debug as m; m.add_sample()"
        )
        res = subprocess.run(
            [sys.executable, "-u", "-c", launcher],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        logs = res.stdout + res.stderr
        self.assertFalse(check_logs(PYTORCH_PATTERNS, logs))
        self.assertFalse(check_logs(TORCHAIR_PY_PATTERNS, logs))
        self.assertFalse(check_logs(TORCHAIR_CPP_PATTERNS, logs))

if __name__ == "__main__":
    unittest.main(verbosity=2)