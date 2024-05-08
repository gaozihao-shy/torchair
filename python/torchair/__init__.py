_INITIALIZED = False


def _lazy_init():
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True

    import os
    import torch
    import pkg_resources
    import torchair.interface

    # Dependency library version verification
    protobuf_version = pkg_resources.get_distribution("protobuf").version

    if not pkg_resources.parse_version(protobuf_version) >= pkg_resources.parse_version("3.13"):
        raise AssertionError


def _lazy_init_fn(fn):
    def _decorator(*args, **kwargs):
        _lazy_init()
        import importlib
        interface = importlib.import_module(f"torchair.interface")
        real_func = getattr(interface, fn.__name__)
        fn(*args, **kwargs)
        return real_func(*args, **kwargs)
    return _decorator


@_lazy_init_fn
def get_npu_backend(*args, **kwargs):
    pass


@_lazy_init_fn
def get_compiler(*args, **kwargs):
    pass


@_lazy_init_fn
def use_internal_format_weight(*args, **kwargs):
    pass


@_lazy_init_fn
def dynamo_export(*args, **kwargs):
    pass


@_lazy_init_fn
def save_graph(*args, **kwargs):
    pass


@_lazy_init_fn
def load_graph(*args, **kwargs):
    pass


class CompilerConfig(object):
    def __new__(cls, *args, **kwargs):
        _lazy_init()
        from torchair.configs.compiler_config import CompilerConfig as src_compiler_config
        return object.__new__(src_compiler_config, *args, **kwargs)


class _Logger:
    def __init__(self):
        self.logger = None

    def __getattr__(self, name):
        self.logger_lazy_init()
        return getattr(self.logger, name)

    def logger_lazy_init(self):
        if self.logger is not None:
            return
        _lazy_init()
        from torchair.core.utils import src_logger
        self.logger = src_logger

logger = _Logger()

__all__ = ['get_compiler', 'get_npu_backend', 'dynamo_export', 'CompilerConfig',
           'use_internal_format_weight', 'logger', 'save_graph', 'load_graph']

