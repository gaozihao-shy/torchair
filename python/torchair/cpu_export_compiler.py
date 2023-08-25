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
from torch._subclasses.fake_tensor import FakeTensor, is_fake

from torchair.core.concrete_graph import ConcreteGraphBase
from torchair.core.utils import logger
from torchair.ge_concrete_graph.fx2ge_converter import GeConcreteGraph as ConcreteGraph
from torchair.configs.compiler_config import CompilerConfig
from torchair.npu_fx_compiler import NpuGraphConverter, _summary
from torchair.ge_concrete_graph.ge_graph import Tensor, TensorSpec, DataType
from torchair.ge_concrete_graph.ge_ir_pb2 import GraphDef
from torchair.ge_concrete_graph.ge_graph import get_default_ge_graph, next_unique_name
from torchair.ge_concrete_graph.ge_graph import compat_as_bytes, torch_type_to_ge_type, is_sym

from torchair.ge_concrete_graph import ge_apis as ge

_g_weight2name = {}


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

    for name, p in model.named_buffers():
        logger.debug(f' named_buffers {name} , tensor id is {id(p)}, size is {p.shape}')
        _g_weight2name[id(p)] = name
    for name, p in model.named_parameters():
        logger.debug(f' named_parameters {name} , tensor id is {id(p)}, size is {p.shape}')
        _g_weight2name[id(p)] = name

    dynamic = False if dynamic_axes is None else True
    model = torch.compile(model,
                          backend=get_export_backend(compiler_config=config),
                          fullgraph=True,
                          dynamic=True)

    with torch.no_grad():
        model(*args, **kwargs)

def trans_sym2shape(gm):
    sym_list = []
    for node in gm.graph.nodes:
        if node.op == "placeholder" and is_sym(node.meta['val']):
            if node.users == {}:
                # 该节点没有被后面使用，直接删除
                gm.graph.erase_node(node)
            else:
                # 记录下该节点的信息，留有后面在构造
                # 分别是：symint信息 、 使用该节点的节点、节点的名字（后面的节点依靠这个记录连边关系）
                sym_list.append((node.meta['val'], list(node.users.keys())[0], node.target))
                node.users = {}
                gm.graph.erase_node(node)
                gm.graph._graph_namespace._used_names.remove(node.target)

    logger.info(f' rewrite sym node: {sym_list}')

    for node in gm.graph.nodes:
        # 再遍历一遍,取其中input中带sx的
        if node.op == "placeholder" and len(sym_list) != 0 and is_fake(node.meta['val']):
            drop_sym_index_list = []
            for i in range(len(sym_list)):
                for j in range(len(node.meta['val'].size())):
                    if sym_list[i][0] == node.meta['val'].size()[j]:
                        logger.debug(
                            f' node: {node}, node.op: {node.op}, node.target: {node.target}, node.users: {node.users}, node.meta: {node.meta}, node.type: {node.type}, node._input_nodes: {node._input_nodes}'
                        )

                        with gm.graph.inserting_after(node):
                            new_add_node = gm.graph.create_node(op="call_function", target=torch.ops.aten.sym_size, args=(node, j), name=sym_list[i][2])
                            new_add_node.users[sym_list[i][1]] = None
                            node.users[new_add_node] = None
                            logger.debug(
                                f' new_add_node: {new_add_node}, new_add_node.op: {new_add_node.op}, new_add_node.target: {new_add_node.target}, new_add_node.users: {new_add_node.users}, new_add_node.meta: {new_add_node.meta}, new_add_node.type: {new_add_node.type}, new_add_node._input_nodes: {new_add_node._input_nodes}'
                            )
                        drop_sym_index_list.append(i)
            # for i in drop_sym_index_list:
            #     del sym_list[i]
    # assert len(sym_list) == 0
    gm.recompile()
    logger.info(f' after trans_sym2shape gm.graph: {gm.graph}')

    return gm

class _NpuFxExportCompiler:

    def __init__(self, compiler_config: CompilerConfig) -> None:
        self.config = compiler_config

    def __call__(self, gm: torch.fx.GraphModule,
                 example_inputs: List[torch.Tensor]):
        logger.info(f'compiler inputs')
        for i, inp in enumerate(example_inputs):
            logger.info(f'  input {i}: {inp}')
        logger.info(f'  graph: {gm.graph}')

        gm = trans_sym2shape(gm)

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
                if id(inp) in _g_weight2name:
                    file_id = _g_weight2name[id(inp)]
                    logger.debug(
                        f'  Weight {i} dtype: {inp.dtype} shape: {inp.shape}'
                    )
                    # file_id是对于json文件的输入格式才有的概念，对本场景，不需要设置file_id
                    y = ge.FileConstant(shape=list(inp.shape),
                                        dtype=torch_type_to_ge_type(inp.dtype),
                                        file_path=file_path + "/" + file_id,
                                        node_name=export_graph.op[i].name)
                    export_graph.op[i].Clear()
                    export_graph.op[i].MergeFrom(y._node)

            # print(export_graph)
            concrete_graph.dump_export(
                self.config.debug.graph_dump.full_path(file_path + "/dynamo"))

            concrete_graph.export()

            logger.info(f'save Parameter tensor to file...')
            for i, inp in enumerate(args):
                if id(inp) in _g_weight2name:
                    file_id = _g_weight2name[id(inp)]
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
