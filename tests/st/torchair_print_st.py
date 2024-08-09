import unittest
import io
import sys
import torch
import torchair


class CapturedStdout:
    def __init__(self):
        self.stdout = io.StringIO()
        self._original_stdout = sys.stdout

    def __enter__(self):
        sys.stdout = self.stdout
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self._original_stdout

    def non_empty_lines(self):
        lines = [s.strip() for s in self.stdout.getvalue().split("\n")]
        return [s for s in lines if s]


class NpuPrintSt(unittest.TestCase):
    def test_summarize_1(self):
        def func(v):
            torchair.ops.npu_print("x =", v, summarize_num=1)
            v = torch.abs(v)
            torchair.ops.npu_print("abs(x) =", v, summarize_num=1)
            v = torch.add(v, 1)
            torchair.ops.npu_print("add(abs(x), 1) =", v, summarize_num=1)
            return v

        t = torch.ones(10, 10, dtype=torch.bfloat16)
        t = torch.neg(t)

        expect_output = """
x = [[-1 ... -1]
...
[-1 ... -1]]
abs(x) = [[1 ... 1]
...
[1 ... 1]]
add(abs(x), 1) = [[2 ... 2]
...
[2 ... 2]]
"""

        with CapturedStdout() as stdout:
            func(t)
        lines = stdout.non_empty_lines()
        expect_lines = [s.strip() for s in expect_output.split("\n") if s.strip()]
        self.assertEqual(len(lines), len(expect_lines))
        for x, y in zip(lines, expect_lines):
            self.assertEqual(x, y)

        compiled_model = torch.compile(func)
        with CapturedStdout() as stdout:
            compiled_model(t)
        lines = stdout.non_empty_lines()
        self.assertEqual(len(lines), len(expect_lines))
        for x, y in zip(lines, expect_lines):
            self.assertEqual(x, y)

    def test_summarize_neg1(self):
        def func(v):
            torchair.ops.npu_print("x =", v, summarize_num=-1)
            v = torch.abs(v)
            torchair.ops.npu_print("abs(x) =", v, summarize_num=-1)
            v = torch.add(v, 1)
            torchair.ops.npu_print("add(abs(x), 1) =", v, summarize_num=-1)
            return v

        t = torch.ones(2, 2, dtype=torch.bfloat16)
        t = torch.neg(t)

        expect_output = """
x = [[-1 -1]
[-1 -1]]
abs(x) = [[1 1]
[1 1]]
add(abs(x), 1) = [[2 2]
[2 2]]
"""

        with CapturedStdout() as stdout:
            func(t)
        lines = stdout.non_empty_lines()
        expect_lines = [s.strip() for s in expect_output.split("\n") if s.strip()]
        self.assertEqual(len(lines), len(expect_lines))
        for x, y in zip(lines, expect_lines):
            self.assertEqual(x, y)

        compiled_model = torch.compile(func)
        with CapturedStdout() as stdout:
            compiled_model(t)
        lines = stdout.non_empty_lines()
        self.assertEqual(len(lines), len(expect_lines))
        for x, y in zip(lines, expect_lines):
            self.assertEqual(x, y)

    def test_invalid_summarize(self):
        self.assertRaises(ValueError, torchair.ops.npu_print, "x =", torch.ones(2, 2), summarize_num=0)
        self.assertRaises(ValueError, torchair.ops.npu_print, "x =", torch.ones(2, 2), summarize_num=-2)


if __name__ == '__main__':
    unittest.main()
