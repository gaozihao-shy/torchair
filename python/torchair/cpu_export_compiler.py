import functools
from collections import defaultdict
import operator
from typing import List, Callable, Any, Dict, Tuple, Union, Optional, Sequence, Mapping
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
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec, DataType
from torchair.ge_concrete_graph.ge_ir_pb2 import GraphDef
from torchair.ge_concrete_graph.ge_graph import get_default_ge_graph, next_unique_name
from torchair.ge_concrete_graph.ge_graph import compat_as_bytes, torch_type_to_ge_type
from torchair.ge_concrete_graph import ge_apis as ge

_g_parameter2name = {}


def dynamo_export(*args,
                  model: torch.nn.Module,
                  export_path: str = None,
                  export_name: str = None,
                  dynamic_axes: Optional[Union[Mapping[str, Mapping[int, str]],
                                               Mapping[str,
                                                       Sequence[int]]]] = None,
                  input_names: Optional[Sequence[str]] = None,
                  output_names: Optional[Sequence[str]] = None,
                  **kwargs):
    logger.info(f'dynamo_export...')
    config = CompilerConfig()
    config.debug.graph_dump.type = "pbtxt"
    config.export_path_dir = "./export_file" if export_path is None else export_path
    config.export_name = "export.air" if export_name is None else export_name
    for name, p in model.named_parameters():
        logger.debug(f' named_parameters {name} : {id(p)}')
        _g_parameter2name[id(p)] = name
    dynamic = False if dynamic_axes is None else True
    model = torch.compile(model,
                          backend=get_export_backend(compiler_config=config),
                          fullgraph=True,
                          dynamic=dynamic)

    with torch.no_grad():
        model(*args, **kwargs)


class _NpuFxExportCompiler:

    def __init__(self, compiler_config: CompilerConfig) -> None:
        self.config = compiler_config

    def __call__(self, gm: torch.fx.GraphModule,
                 example_inputs: List[torch.Tensor]):
        logger.info(f'compiler inputs')
        for i, inp in enumerate(example_inputs):
            logger.info(f'  input {i}: {inp}')
        logger.info(f'  graph: {gm.graph}')

        concrete_graph: ConcreteGraphBase = NpuGraphConverter(
            gm, graph=ConcreteGraph(self.config)).run(*example_inputs)

        def export(*args, concrete_graph, file_path, **kwargs):
            logger.debug('export inputs')
            for i, inp in enumerate(args):
                logger.debug(f'  input {i}: {_summary(inp)}')
            for k, v in kwargs.items():
                logger.debug(f'  input {k}: {_summary(v)}')

            export_graph = concrete_graph.export_graph
            export_graph.MergeFrom(concrete_graph.graph._proto)

            if os.path.exists(file_path) is False:
                os.mkdir(file_path)
            # TODO： 需要考虑kwargs中也有权重
            for k, v in kwargs.items():
                raise Exception('tensor in kwargs')
            for i, inp in enumerate(args):
                if isinstance(inp, torch.nn.parameter.Parameter):
                    if id(inp) in _g_parameter2name:
                        file_id = _g_parameter2name[id(inp)]
                    else:
                        raise Exception('find unknow Parameter')
                    logger.debug(
                        f'  Parameter {i} dtype: {inp.dtype} shape: {inp.shape}'
                    )
                    # file_id是对于json文件的输入格式才有的概念，对本场景，不需要设置file_id
                    y = ge.FileConstant(shape=list(inp.shape),
                                        dtype=torch_type_to_ge_type(inp.dtype),
                                        file_path=file_path + "/" + file_id,
                                        node_name=export_graph.op[i].name)
                    export_graph.op[i].Clear()
                    export_graph.op[i].MergeFrom(y._node)

            print(export_graph)
            concrete_graph.dump_export(
                self.config.debug.graph_dump.full_path(file_path + "/dynamo"))

            concrete_graph.export()

            logger.info(f'save Parameter tensor to file...')
            for i, inp in enumerate(args):
                if isinstance(inp, torch.nn.parameter.Parameter):
                    if id(inp) in _g_parameter2name:
                        file_id = _g_parameter2name[id(inp)]
                    else:
                        raise Exception('find unknow Parameter')
                    # TODO: 连续性判断？
                    inp.numpy().tofile(file_path + "/" + file_id)
            logger.info(f'save Parameter tensor to file over...')

            if export_graph.op[-1].type == "NetOutput":
                output_num = len(export_graph.op[-1].input)
            else:
                raise Exception(
                    'NetOutput is not last node in export graph, something wrong!'
                )
            return [torch.Tensor() for i in range(output_num)]

        # TODO: 前端切分需要分开存权重文件
        # rank = torch.distributed.get_rank()
        return functools.partial(export,
                                 concrete_graph=concrete_graph,
                                 file_path=self.config.export_path_dir.value)


def get_compiler(compiler_config: CompilerConfig = None):
    if compiler_config is None:
        compiler_config = CompilerConfig()
    return _NpuFxExportCompiler(compiler_config)


def _export_backend(gm: torch.fx.GraphModule,
                    example_inputs: List[torch.Tensor],
                    compiler_config: CompilerConfig = None,
                    custom_decompositions: Dict = {}):
    decompositions = get_decompositions([])
    decompositions.update(custom_decompositions)
    compiler = get_compiler(compiler_config)
    return aot_module_simplified(gm,
                                 example_inputs,
                                 fw_compiler=compiler,
                                 decompositions=decompositions)


def get_export_backend(*,
                       compiler_config: CompilerConfig = None,
                       custom_decompositions: Dict = {}):
    return functools.partial(_export_backend,
                             compiler_config=compiler_config,
                             custom_decompositions=custom_decompositions)
