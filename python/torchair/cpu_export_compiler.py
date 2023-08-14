import functools
from collections import defaultdict
import operator
from typing import List, Callable, Any, Dict, Tuple, Union
import os
import torch
from torch.fx import Interpreter
from torch.fx.node import Argument, Target
from torch._functorch.aot_autograd import aot_module_simplified
from torch._decomp import get_decompositions

from torchair.core.concrete_graph import ConcreteGraphBase
from torchair.core.utils import logger
from torchair.ge_concrete_graph.fx2ge_converter import GeConcreteGraph as ConcreteGraph
from torchair.configs.compiler_config import CompilerConfig
from torchair.npu_fx_compiler import NpuGraphConverter, _summary

import google.protobuf.json_format as json_format
from google.protobuf import message
from torchair.ge_concrete_graph.ge_ir_pb2 import GraphDef
from torchair.ge_concrete_graph.ge_graph import get_default_ge_graph, next_unique_name
from torchair.ge_concrete_graph.ge_graph import compat_as_bytes
from torchair.ge_concrete_graph import ge_apis as ge

class _NpuFxExportCompiler:
    def __init__(self, compiler_config: CompilerConfig) -> None:
        self.config = compiler_config

    def __call__(self, gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor]):
        logger.info(f'compiler inputs')
        for i, inp in enumerate(example_inputs):
            logger.info(f'  input {i}: {inp}')
        logger.info(f'  graph: {gm.graph}')

        concrete_graph: ConcreteGraphBase = NpuGraphConverter(
            gm, graph=ConcreteGraph(self.config)).run(*example_inputs)

        def export(*args, concrete_graph, file_path, **kwargs):
            logger.debug('export inputs')
            for i, inp in enumerate(args):
                logger.debug(f'  args input {i}: {_summary(inp)}')
            for k, v in kwargs.items():
                logger.debug(f'  kwargs input {k}: {_summary(v)}')

            export_graph = GraphDef()
            export_graph.MergeFrom(concrete_graph.graph._proto)

            if os.path.exists(file_path) is False:
                os.mkdir(file_path)
            
            for i, inp in enumerate(args):
                if isinstance(inp, torch.nn.parameter.Parameter):
                    file_id = next_unique_name(None, "weight")
                    y = ge.FileConstant(shape=[2, 2], dtype=1, file_id=file_id, node_name=export_graph.op[i].name)
                    export_graph.op[i].Clear()
                    export_graph.op[i].MergeFrom(y._node)
                    inp.numpy().tofile(file_path + "/" + file_id)

            concrete_graph._graph_export = export_graph
            logger.debug(f'   export graph :  {export_graph}')
            concrete_graph.export()
            return

        return functools.partial(export, concrete_graph=concrete_graph, file_path="./save_parameter_path")


def get_compiler(compiler_config: CompilerConfig = None):
    if compiler_config is None:
        compiler_config = CompilerConfig()
    return _NpuFxExportCompiler(compiler_config)


def _export_backend(gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor],
                 compiler_config: CompilerConfig = None, custom_decompositions: Dict = {}):
    decompositions = get_decompositions([])
    decompositions.update(custom_decompositions)
    compiler = get_compiler(compiler_config)
    return aot_module_simplified(gm, example_inputs, fw_compiler=compiler, decompositions=decompositions)


def get_export_backend(*, compiler_config: CompilerConfig = None, custom_decompositions: Dict = {}):
    return functools.partial(_export_backend, compiler_config=compiler_config, custom_decompositions=custom_decompositions)
