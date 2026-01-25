import re
import sys
import os
import types
from contextlib import contextmanager


class StrRep:
    def __init__(self, value, str_value=None):
        self.value = value
        self.str_value = str_value if str_value else value

    def __str__(self):
        return self.str_value

    def __repr__(self):
        return self.value

    def __hash__(self):
        return hash(self.value)

    def __lt__(self, other):
        return self.value < other.value

    def __eq__(self, value: object) -> bool:
        return self.value == value


def camel_to_snake(name):
    s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
    return re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1).lower()


def is_kernel_need_stub(graph_name):
    if os.getenv('DEVELOP_ON_CPU', None) == "1":
        return True
    return False


def _load_stub_modules(graph_name):
    need_stub = is_kernel_need_stub(graph_name)
    if need_stub:
        from npu_extension_for_inductor.common.revert_ascir import PyAutofuseStub, AscCompilerStub
        sys.modules["autofuse"] = types.ModuleType("autofuse")
        sys.modules["autofuse.pyautofuse"] = PyAutofuseStub()
        sys.modules["autofuse.compile_adapter"] = AscCompilerStub()
    try:
        yield
    finally:
        if need_stub:
            sys.modules.pop('autofuse', None)
            sys.modules.pop('autofuse.pyautofuse', None)
            sys.modules.pop('autofuse.compile_adapter', None)


@contextmanager
def load_compiler(graph_name):
    yield from _load_stub_modules(graph_name)


@contextmanager
def load_autofuser(graph_name):
    yield from _load_stub_modules(graph_name)
