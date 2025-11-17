import sys
import io
import logging
import torch
import torchair
import types
from contextlib import contextmanager
from torchair.core.utils import logger

torchair.logger,setLevel(logging.DEBUG)


@contextmanager
def capture_stdout():
    """
    Context manager to capture stdout output.

    Usage:
    with capture_stdout() as stdout:
        # code that prints to stdout
        print("Error message", file=sys.stdout)
    captured_output = stdout.getvalue()
    """

    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield sys.stdout
    finally:
        captured_output = sys.stdout.getvalue()
        sys.stdout = old_stdout
        # Optionally print the captured output if you want to see it
        print("Captured stdout message:\n", captured_output, file=old_stdout)


@contextmanager
def capture_logger():
    """
    Context manager to capture python logger output.

    Usage:
    with capture_logger() as stdout:
        # code that prints to stdout by logger
    captured_output = stdout.getvalue()
    """

    capture_logger = logging.getLogger()
    stream_io = io.StringIO()
    handler = logging.StreamHandler(stream_io)
    capture_logger.addHandler(handler)

    try:
        yield stream_io
    finally:
        captured_output = stream_io.getvalue()
        capture_logger.removeHandler(handler)

        # Optionally print the captured output if you want to see it
        print("Captured logger message:\n", captured_output)


def generate_faked_module():
    def is_available():
        return True

    # create a new module to fake torch.npu dynamicaly
    npu = types.ModuleType("npu")

    npu.is_available = is_available

    return npu


# define stub func
def stub_is_gte_cann_version(version, module="CANN"):
    logger.debug('[Stub] run stub func _is_gte_cann_version, and return True.')
    return True


# define stub utils submodule
class StubUtils:
    def __init__(self):
        logger.debug('[Stub] new stub module utils.')
        self._is_gte_cann_version = stub_is_gte_cann_version


# define stub npu submodule
class StubNpu:
    def __init__(self):
        logger.debug('[Stub] new stub module npu.')
        self.utils = StubUtils


def patch_torch_npu_module():
    original_module = None
    if 'torch_npu' in sys.modules:
        original_module = sys.modules['torch_npu']

    module = ModuleNpu
    module.npu = StubNpu
    module.__all__ = ['npu']

    sys.modules['torch_npu'] = module
    logger.debug('[Stub] Original torch_npu module is replaced by stub implementation: %s', sys.modules['torch_npu'])
    return original_module


class ModuleNpu:
    def __init__(self):
        logger.debug('[ModuleNpu] new module npu.')
        
    def npu_add_rms_norm(self, x1, x2, gamma):
        return torch.ops.npu.npu_add_rms_norm.default(x1, x2, gamma)

    def npu_dynamic_quant(self, y, smooth_scales):
        return torch.ops.npu.npu_dynamic_quant.default(y, smooth_scales=smooth_scales)

    def npu_add_rms_norm_dynamic_quant(self, x1, x2, gamma, smooth_scale1, output_mask):
        return torch.ops.npu.npu_add_rms_norm_dynamic_quant.default(x1, x2, gamma, smooth_scale1=smooth_scale1, output_mask=output_mask)

    def npu_add_rms_norm_dynamic_quant(self, x1, x2, gamma, output_mask):
        return torch.ops.npu.npu_add_rms_norm_dynamic_quant.default(x1, x2, gamma, output_mask=output_mask)

    def npu_add_rms_norm_cast(self, x1, x2, gamma):
        return torch.ops.npu.npu_add_rms_norm_cast.default(x1, x2, gamma)