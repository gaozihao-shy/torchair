import functools
from typing import List, Callable, Any, Dict, Tuple, Union, Optional, Sequence, Mapping
import os, sys
import torch
from torch._functorch.aot_autograd import aot_module_simplified
from torch._decomp import get_decompositions
from torch._subclasses.fake_tensor import FakeTensor, is_fake
import torch.utils._pytree as pytree
from torch.fx import Interpreter
from torch.fx.node import Argument, Target
from torch._subclasses.fake_tensor import FakeTensorMode

from torchair.core.concrete_graph import ConcreteGraphBase
from torchair.core.utils import logger
from torchair.ge_concrete_graph.fx2ge_converter import GeConcreteGraph as ConcreteGraph
from torchair.configs.compiler_config import CompilerConfig
from torchair.npu_fx_compiler import NpuGraphConverter, _summary
from torchair.ge_concrete_graph.ge_graph import torch_type_to_ge_type, is_sym
from torchair.ge_concrete_graph import ge_apis as ge

_g_weight2name = {}
_g_input2name = {}
_g_dynamic = None

def _get_export_config(export_path, export_name):
    config = CompilerConfig()
    config.debug.graph_dump.type = "pbtxt"

    rank = None
    try:
        rank = torch.distributed.get_rank()
    except RuntimeError:
        logger.info(f'not pytorch segmentation')

    if rank is not None:
        config.export_path_dir = "./export_file_rank_" + str(
            rank) if export_path is None else export_path + "_rank_" + str(
                rank)
        config.export_name = "export_rank" + str(
            rank) + ".air" if export_name is None else export_name + str(
                rank) + ".air"
    else:
        config.export_path_dir = "./export_file" if export_path is None else export_path
        config.export_name = "export.air" if export_name is None else export_name

    return config

def _save_name(*args, model: torch.nn.Module, input_names: Optional[Sequence[str]] = None, **kwargs):
    global _g_weight2name
    global _g_input2name
    flat_args, _ = pytree.tree_flatten((args, kwargs))
    if input_names is not None:
        flat_args_new = []
        for inp in flat_args:
            if isinstance(inp, torch.Tensor):
                flat_args_new.append(inp)
        flat_args = flat_args_new
        assert len(flat_args) == len(input_names)

        # TODO: 如果用户输入被fx过滤掉，这个场景遗留下个迭代处理
        for i, inp in enumerate(flat_args):
            _g_input2name[id(inp)] = input_names[i]

    for name, p in model.named_buffers():
        logger.debug(
            f' named_buffers {name} , tensor id is {id(p)}, size is {p.shape}')
        _g_weight2name[id(p)] = name
    for name, p in model.named_parameters():
        logger.debug(
            f' named_parameters {name} , tensor id is {id(p)}, size is {p.shape}'
        )
        _g_weight2name[id(p)] = name

def _get_dynamic_status(dynamic_axes: Optional[Union[Mapping[str, Mapping[int, str]],
                                               Mapping[str,
                                                       Sequence[int]]]] = None,
                        input_names: Optional[Sequence[str]] = None):
    global _g_dynamic
    _g_dynamic = False if dynamic_axes is None else True

    for key, value in dynamic_axes.items():
        if key in input_names:
            print(value)

    return _g_dynamic

def dynamo_export(*args,
                  model: torch.nn.Module,
                  export_path: str = None,
                  export_name: str = None,
                  dynamic_axes: Optional[Union[Mapping[str, Mapping[int, str]],
                                               Mapping[str,
                                                       Sequence[int]]]] = None,
                  input_names: Optional[Sequence[str]] = None,
                  **kwargs):
    logger.info(f'dynamo_export: export_path: {export_path}, export_name: {export_name}, ' +
                f'dynamic_axes: {dynamic_axes}, input_names: {input_names}')
    config = _get_export_config(export_path, export_name)
    _save_name(*args, model=model, input_names=input_names, **kwargs)

    status = _get_dynamic_status(dynamic_axes, input_names)

    logger.info(f'dynamo_export and dynamic = {status}')

    model = torch.compile(model,
                          backend=get_export_backend(compiler_config=config),
                          fullgraph=True,
                          dynamic=status)

    with torch.no_grad():
        model(*args, **kwargs)


def _dynamic_trans(gm: torch.fx.GraphModule):
    will_del_node_list = []
    for node in gm.graph.nodes:
        if node.op == "placeholder" and is_sym(node.meta['val']):
            if node.users == {}:
                # 该节点没有被后面使用，直接删除
                gm.graph.erase_node(node)
            else:
                # 记录下该节点的信息，留有后面再替换
                will_del_node_list.append(node)

    logger.info(f' will_del_node_list: {will_del_node_list}')

    for node in gm.graph.nodes:
        if node.op == "placeholder" and len(will_del_node_list) and is_fake(
                node.meta['val']):
            drop_sym_index_list = []
            for i, will_del_node in enumerate(will_del_node_list):
                for j in range(len(node.meta['val'].size())):
                    # (node.meta['val'], list(node.users.keys())[0], node.target)
                    # 分别是：symint信息 、 使用该节点的节点、节点的名字（后面的节点依靠这个记录连边关系）
                    if will_del_node.meta['val'] == node.meta['val'].size()[j]:
                        logger.debug(
                            f' will replaced node: {will_del_node}, op: {will_del_node.op}, target: {will_del_node.target}' +
                            f' users: {will_del_node.users}, meta: {will_del_node.meta}, type: {will_del_node.type},' +
                            f' input_nodes: {will_del_node._input_nodes}'
                        )

                        with gm.graph.inserting_after(node):
                            new_add_node = gm.graph.create_node(
                                op="call_function",
                                target=torch.ops.aten.sym_size,
                                args=(node, j))
                            will_del_node.replace_all_uses_with(
                                new_add_node, propagate_meta=True)
                            logger.debug(
                                f' new_add_node: {new_add_node}, op: {new_add_node.op}, target: {new_add_node.target},' +
                                f' users: {new_add_node.users}, meta: {new_add_node.meta}, type: {new_add_node.type},' +
                                f' input_nodes: {new_add_node._input_nodes}'
                            )
                        gm.graph.erase_node(will_del_node)
                        drop_sym_index_list.append(i)

            for index in reversed(drop_sym_index_list):
                del will_del_node_list[index]

    assert len(will_del_node_list) == 0

    gm.graph.lint()
    gm.graph.eliminate_dead_code()
    gm.recompile()
    logger.info(f' after dynamic_trans gm.graph: {gm.graph}')
    return gm


def _change_node_name(gm: torch.fx.GraphModule, inputs):
    nums_placeholder = 0
    new_placeholder_list = []
    for node in gm.graph.nodes:
        if node.op == "placeholder" and node not in new_placeholder_list:
            nums_placeholder += 1
            assert len(inputs) >= nums_placeholder
            with gm.graph.inserting_after(node):
                logger.debug(
                    f' will replaced node: {node}, op: {node.op}, target: {node.target}' +
                    f' users: {node.users}, meta: {node.meta}, type: {node.type},' +
                    f' input_nodes: {node._input_nodes}'
                )
                global _g_weight2name
                global _g_input2name
                if id(inputs[nums_placeholder - 1]) in _g_weight2name.keys():
                    name = _g_weight2name[id(inputs[nums_placeholder - 1])]
                elif _g_input2name is not None and id(inputs[nums_placeholder - 1]) in _g_input2name.keys():
                    name = _g_input2name[id(inputs[nums_placeholder - 1])]
                elif _g_input2name is None:
                    name = node.target
                else:
                    raise Exception("can not in this case, something error")

                new_add_node = gm.graph.create_node(
                    op="placeholder",
                    target=name.replace(".", "_"))
                node.replace_all_uses_with(
                    new_add_node, propagate_meta=True)
                new_placeholder_list.append(new_add_node)
                logger.debug(
                    f' new_add_node: {new_add_node}, op: {new_add_node.op}, target: {new_add_node.target},' +
                    f' users: {new_add_node.users}, meta: {new_add_node.meta}, type: {new_add_node.type},' +
                    f' input_nodes: {new_add_node._input_nodes}'
                )
            gm.graph.erase_node(node)
    gm.graph.lint()
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return gm

def _get_output_node(graph: torch.fx.Graph):
    for node in graph.nodes:
        if node.op == "output":
            return node

def _get_fake_output(gm: torch.fx.GraphModule):
    # 离线export是借助aot trace成fx图，由于我们没有执行，没法天然的拿到真实的输出。
    # 需要构造输出来：骗过原生流程的一些校验，如aot的校验输出个数，torch.size()要校验参数类型，以后可能有更多校验场景需要完善
    output_node = _get_output_node(gm.graph)
    logger.info(
        f' output_node: {output_node}, op: {output_node.op}, target: {output_node.target},' +
        f' users: {output_node.users}, meta: {output_node.meta},' +
        f' type: {output_node.type}, _input_nodes: {output_node._input_nodes}'
    )
    fake_output = []
    for input in output_node._input_nodes:
        if is_sym(input.meta['val']):
            fake_output.append(1)
        elif is_fake(input.meta['val']):
            fake_output.append(torch.tensor([]))
        else:
            raise Exception(f"unexception type {type(input)}")

    return fake_output


def _trans_weight2fileconst(flat_args, export_graph, file_path):
    global _g_weight2name
    for i, inp in enumerate(flat_args):
        if id(inp) in _g_weight2name:
            logger.debug(f'  Weight {i} dtype: {inp.dtype} shape: {inp.shape}')
            # file_id是对于json文件的输入格式才有的概念，对本场景，不需要设置file_id
            y = ge.FileConstant(shape=list(inp.shape),
                                dtype=torch_type_to_ge_type(inp.dtype),
                                file_path=file_path + "/" + export_graph.op[i].name,
                                node_name=export_graph.op[i].name)
            export_graph.op[i].Clear()
            export_graph.op[i].MergeFrom(y._node)
        if _g_input2name is not None and id(inp) in _g_input2name.keys():
            # data = ge.Data(index=len(self._inputs), dtype=dtype,
            #     shape=shape, placement='CPU' if (placement == Placement.HOST) else 'NPU', name=target)
            # def Data(*, index: int, dtype: int, shape: List[int] = None, format: str = "ND", placement:str, name: str = None) -> Tensor:
            #     op = get_default_ge_graph().op.add()
            #     op.type = "Data"
            #     op.name = next_unique_name(name, "Data")
            #     op.attr["index"].i = index

            #     desc = op.output_desc.add()
            #     desc.name = "y"
            #     desc.dtype = _ge_dtype_to_ge_proto_dtype(dtype)
            #     desc.layout = format
            #     assert placement in ["NPU", "CPU"], f"placement should be NPU or CPU, but got {placement}"
            #     desc.device_type = placement
            #     if shape is not None:
            #         desc.shape.dim.extend(shape)
            #     else:
            #         desc.shape.dim.extend([-2])

            #     op.input_desc.add().CopyFrom(desc)
            #     op.input_desc[-1].name = "x"

            #     return Tensor(op)
            
            print(_g_input2name[id(inp)])
            print(export_graph.op[i])
            print(export_graph.op[i].output_desc)
            print(export_graph.op[i].attr)
            print(export_graph.op[i].input_desc)
            print(dir(export_graph.op[i].output_desc))
            # print(export_graph.op[i].output_desc.shape)


def _save_weight2file(flat_args, file_path):
    logger.info(f'save Parameter tensor to file...')
    global _g_weight2name
    weight_nums = len(_g_weight2name)
    for i, inp in enumerate(flat_args):
        if id(inp) in _g_weight2name:
            file_id = _g_weight2name[id(inp)]
            inp.numpy().tofile(file_path + "/" + file_id)
            print('\r save weight {0}% {1}/{2}'.format(min(100, int(i / weight_nums * 100)), i, weight_nums), end='')
    print(" ")
    logger.info(f'save Parameter tensor to file over...')


class _NpuFxExportCompiler:

    def __init__(self, compiler_config: CompilerConfig) -> None:
        self.config = compiler_config

    def __call__(self, gm: torch.fx.GraphModule,
                 example_inputs: List[torch.Tensor]):

        def export(*args, example_inputs, gm, file_path, **kwargs):
            flat_args, _ = pytree.tree_flatten((args, kwargs))
            assert len(flat_args) == len(example_inputs)
            example_inputs_new = []
            flat_args_new = []
            global _g_dynamic

            for i in range(len(example_inputs)):
                logger.info(f'input {i}: fake tensor {example_inputs[i]}, real tensor {flat_args[i]}')
                if not is_sym(example_inputs[i]) and _g_dynamic is True:
                    # 删除输入中的sx
                    example_inputs_new.append(example_inputs[i])
                    flat_args_new.append(flat_args[i])

            logger.info(f'origin graph: {gm.graph}')

            if _g_dynamic is True:
                # 消除fx图中的sx
                gm = _dynamic_trans(gm)
            else:
                example_inputs_new = example_inputs
            # 改node的name
            gm = _change_node_name(gm, flat_args_new)

            logger.info(f' export gm.graph: {gm.graph}')

            with FakeTensorMode(allow_non_fake_inputs=True):
                concrete_graph: ConcreteGraphBase = NpuGraphConverter(
                    gm, graph=ConcreteGraph(self.config)).run(*example_inputs_new)

            export_graph = concrete_graph.export_graph
            export_graph.MergeFrom(concrete_graph.graph._proto)

            if os.path.exists(file_path) is False:
                os.mkdir(file_path)

            _trans_weight2fileconst(flat_args_new, export_graph, file_path)

            concrete_graph.export()
            concrete_graph.dump_export(
                self.config.debug.graph_dump.full_path(file_path + "/dynamo"))

            _save_weight2file(flat_args_new, file_path)

            return _get_fake_output(gm)

        return functools.partial(export,
                                 example_inputs=example_inputs,
                                 gm=gm,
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
