import pkg_resources
from functools import lru_cache

# Dependency library version verification
protobuf_version = pkg_resources.get_distribution("protobuf").version

if not pkg_resources.parse_version(protobuf_version) >= pkg_resources.parse_version("3.13"):
    raise AssertionError

@lru_cache
def _lazy_init():
    import os
    import torch
    from torchair.ge_concrete_graph import ge_converter
    from torchair.ge_concrete_graph.compiled_model import CompiledModel


def get_compiler(*args, **kwargs):
    _lazy_init()
    from torchair.npu_fx_compiler import get_compiler as src_get_compiler
    return src_get_compiler(*args, **kwargs)


def get_npu_backend(*args, **kwargs):
    _lazy_init()
    from torchair.npu_fx_compiler import get_npu_backend as src_get_npu_backend
    return src_get_npu_backend(*args, **kwargs)


def dynamo_export(*args, **kwargs):
    _lazy_init()
    from torchair.dynamo_export import dynamo_export as src_dynamo_export
    return src_dynamo_export(*args, **kwargs)


def CompilerConfig(*args, **kwargs):
    _lazy_init()
    from torchair.configs.compiler_config import CompilerConfig as src_compiler_config
    return src_compiler_config(*args, **kwargs)


def use_internal_format_weight(*args, **kwargs):
    _lazy_init()
    from torchair.experimental.inference import use_internal_format_weight as src_internal_format
    return src_internal_format(*args, **kwargs)


def logger(*args, **kwargs):
    _lazy_init()
    from torchair.core.utils import logger as src_logger
    return src_logger(*args, **kwargs)


def save_graph(*args, **kwargs):
    _lazy_init()
    from torchair.compiled_model import save_graph as src_save_graph
    return src_save_graph(*args, **kwargs)


def load_graph(*args, **kwargs):
    _lazy_init()
    from torchair.compiled_model import load_graph as src_load_graph
    return src_load_graph(*args, **kwargs)


__all__ = ['get_compiler', 'get_npu_backend', 'dynamo_export', 'CompilerConfig',
           'use_internal_format_weight', 'logger', 'save_graph', 'load_graph']


