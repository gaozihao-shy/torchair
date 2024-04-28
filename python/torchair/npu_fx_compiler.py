import functools
import operator
import copy
from typing import List, Callable, Any, Dict, Tuple, Union
import logging
import sys

import torch
from torch._C import DispatchKey
from torch._subclasses.fake_tensor import is_fake
import torch.utils._pytree as pytree
from torch.fx import Interpreter
from torch.fx.node import Argument, Target
from torch._functorch.aot_autograd import aot_module_simplified
from torch._functorch.partitioners import default_partition
from torch._subclasses.fake_tensor import FakeTensor

try:
    from torch._dynamo.allowed_functions import is_builtin_callable
except ModuleNotFoundError:
    from torch._dynamo.trace_rules import is_builtin_callable

from torch._decomp import get_decompositions, decomposition_table
from torch.profiler import record_function
from torch.utils._mode_utils import no_dispatch
from torch._dynamo.utils import detect_fake_mode

from torchair.core.concrete_graph import ConcreteGraphBase, ValuePack, _is_symlist
from torchair.core.utils import logger
from torchair.ge_concrete_graph.ge_graph import Tensor, is_sym, _torch_tensor_to_ge_const
from torchair.ge_concrete_graph.utils import get_used_syms_in_meta, set_npu_outputs_view_info, \
    set_meta_tensor_info, update_npu_outputs_sym_info
from torchair.ge_concrete_graph.fx2ge_converter import GeConcreteGraph as ConcreteGraph, set_ge_outputs
from torchair.ge_concrete_graph.contiguous import contiguous, gen_contiguous_stride, gen_contiguous_storagesize
from torchair.configs.compiler_config import CompilerConfig
from torchair.fx_summary import summarize_fx_graph
from torchair.fx_dumper import NpuFxDumper
from torchair.utils.custom_aot_functions import aot_module_simplified_joint
from torchair.utils import add_npu_patch
from torchair.utils.error_code import pretty_error_msg

aten = torch.ops.aten
view_white_list = {'aten.permute.default': 0, 'aten.view.default': 0, 'aten.transpose.int': 0, 'aten.t.default': 0,
                   'aten.slice.Tensor': 0}


def get_default_decompositions():
    default_decompositions = []
    if "torchair.ge_concrete_graph.ge_converter.experimental.hcom_alltoall" in sys.modules:
        default_decompositions.append(torch.ops.npu_define.all_to_all_single)
        default_decompositions.append(torch.ops.npu_define.all_to_all)
    if "torchair.ge_concrete_graph.ge_converter.experimental.hcom_allgather" in sys.modules:
        default_decompositions.append(torch.ops.npu_define.allgather)
    return default_decompositions


def _unpack_meta_list(args):
    return [(arg.meta if (isinstance(arg, ValuePack)) else arg) for arg in args]


def _unpack_meta(args, kwargs):
    unpacked_args = []
    unpacked_kwargs = {}

    def _get_meta_part(arg):
        if isinstance(arg, (list, tuple)) and any(isinstance(v, ValuePack) for v in arg):
            return _unpack_meta_list(arg)
        elif isinstance(arg, ValuePack):
            return arg.meta
        else:
            return arg

    for arg in args:
        unpacked_args.append(_get_meta_part(arg))

    for key, value in kwargs.items():
        unpacked_kwargs[key] = _get_meta_part(value)

    return list(unpacked_args), unpacked_kwargs


def _safe_str(x):
    try:
        if type(x) is torch.Tensor:
            return f"torch.Tensor(dtype={x.dtype}, size={list(x.size())}"
        return f"{x}"
    except Exception:
        return f"{type(x)}"


def _is_binary_operator(target: Target):
    return target in (operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.pow)


def make_real_tensor_like(meta_outputs):
    if isinstance(meta_outputs, (tuple, list)):
        return [make_real_tensor_like(v) for v in meta_outputs]
    with no_dispatch():
        empty_tensor = torch.empty(meta_outputs.size(), dtype=meta_outputs.dtype)
        ge_empty = _torch_tensor_to_ge_const(empty_tensor)
        ge_empty.set_meta(meta_outputs)
        return ge_empty


def is_zero_element_tensor(tensor):
    return isinstance(tensor, torch.Tensor) and 0 in tensor.size() and not get_used_syms_in_meta(tensor)


def flatten_meta_outputs(meta_outputs):
    flat_outputs = []
    if not isinstance(meta_outputs, (tuple, list)):
        meta_outputs = [meta_outputs]
    for i in meta_outputs:
        if isinstance(i, (tuple, list)):
            flat_outputs.extend(flatten_meta_outputs(i))
        else:
            flat_outputs.append(i)
    return flat_outputs


def is_sym_node(meta_dim, graph_inputs):
    for graph_input in graph_inputs:
        if graph_input.symsize is None:
            continue
        is_single_sym_in_inputs = False
        for dim_val in graph_input.symsize:
            if is_sym(dim_val) and dim_val == meta_dim:
                is_single_sym_in_inputs = True
    return is_single_sym_in_inputs


#对于slice，不支持start，end及stride为动态的场景
#对于rehsape，不支持目标shape为无法获取的动态shape场景
def is_view_case(target, args, meta_outputs, graph):
    if str(target) == 'aten.slice.Tensor':
        if len(args) < 3:
            return True
        if isinstance(args[2], Tensor) or isinstance(args[3], Tensor):
            return False
        if len(args) == 5:
            if isinstance(args[4], Tensor) or args[4] != 1:
                return False
    if str(target) == 'aten.view.default':
        for meta_dim in meta_outputs.size():
            if is_sym(meta_dim):
                return is_sym_node(meta_dim, graph.inputs)
    if str(target) in view_white_list :
        return True
    return False


def _get_npu_outputs_of_view_ops(target, args, meta_outputs, meta_outputs_real):
    input_tensor_index = view_white_list.get(str(target))
    if input_tensor_index is None:
        raise AssertionError("Unsupported case for contiguous.")
    if isinstance(meta_outputs, (tuple, list)):
        view_npu_outputs = [copy.copy(args[input_tensor_index]) for _ in range(len(meta_outputs))]
    elif isinstance(meta_outputs, FakeTensor):
        view_npu_outputs = copy.copy(args[input_tensor_index])
    else:
        raise AssertionError("Other output types are not supported for view ops, except for tensor and tensor list.")

    set_npu_outputs_view_info(view_npu_outputs, meta_outputs)
    set_ge_outputs(view_npu_outputs, meta_outputs_real)
    return view_npu_outputs


def get_view_optimized_outputs(graph, target, args_npu, kwargs_npu, func, args_meta, kwargs_meta, meta_outputs_real):
    if len(args_npu) != len(args_meta) or len(kwargs_npu) != len(kwargs_meta):
        raise AssertionError
    for idx, arg_npu in enumerate(args_npu):
        args_meta[idx] = set_meta_tensor_info(arg_npu, args_meta[idx])

    fake_mode = detect_fake_mode(None)
    with fake_mode:
        meta_outputs = func(target, args_meta, kwargs_meta)

    #判断经过的target是可跳过的view类操作，则刷新反推的meta信息
    #若为不可跳过的view类操作或计算类节点，则对参数做反推的推导
    if is_view_case(target, args_npu, meta_outputs, graph):
        npu_outputs = _get_npu_outputs_of_view_ops(target, args_npu, meta_outputs, meta_outputs_real)
    else:
        args_npu = [contiguous(npu_input, args_meta[idx], graph.inputs) for idx, npu_input in enumerate(args_npu)]
        kwargs_npu = {key: contiguous(val, kwargs_meta[key], graph.inputs) for key, val in kwargs_npu.items()}
        npu_outputs = graph.parse_node(target, args_npu, kwargs_npu, meta_outputs_real)
        update_npu_outputs_sym_info(npu_outputs)
    return npu_outputs


def is_view_optimize(compiler_config: CompilerConfig):
    return compiler_config.experimental_config.enable_view_optimize


def trace_print(f):
    @functools.wraps(f)
    def inner(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any]):
        logger.debug(f'-------------------')
        logger.debug(f'target: {target}')
        for i, inp in enumerate(args):
            logger.debug(f'input {i}: {_safe_str(inp)}')
        for k, v in kwargs.items():
            logger.debug(f'input {k}: {_safe_str(v)}')
        result = f(self, target, args, kwargs)
        logger.debug(f'output {result}')
        return result

    return inner


class NpuGraphConverter(Interpreter):
    """
    Interpreter for collect npu graph meta from fx graph, such as sym of output, input shape ranges, etc.
    TODO: Add doc here
    """

    def __init__(self, *args, graph, **kwargs):
        super().__init__(*args, **kwargs)
        self._graph = graph

    def run_node(self, n):
        if n.stack_trace is not None:
            file_line = n.stack_trace.split(' File ')[-1].replace('\n', '')
            if file_line not in self._graph.graph._python_code:
                self._graph.graph._python_code += f'\n# File {file_line}\n'
            self._graph.graph._python_code += \
                f'## FX Code: ' \
                f'{self._graph.graph.format_python_code(n.name, n._pretty_print_target(n.target), None, n.args, n.kwargs)}\n'

        with self._graph.converter_context(node=n):
            return super().run_node(n)

    def run(self, *args, **kwargs):
        _optimize_fx(self.module)

        with self._graph.context():
            super().run(*args, **kwargs)
            return self._graph

    def _unpack_npu(self, args, kwargs):
        unpacked = []
        unpacked_kwargs = {}

        def _get_npu_part(arg):
            if isinstance(arg, (list, tuple)) and len(arg):
                if _is_symlist(arg):
                    arg = self._graph.parse_symlist(arg)
                else:
                    arg = [(v.npu if isinstance(v, ValuePack) else v)
                           for v in arg]
                return arg
            elif isinstance(arg, ValuePack):
                return arg.npu
            else:
                return arg

        for arg in args:
            unpacked.append(_get_npu_part(arg))

        for key, value in kwargs.items():
            unpacked_kwargs[key] = _get_npu_part(value)

        return unpacked, unpacked_kwargs

    def _wrap(self, fn):
        def inner(target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any]):
            func = getattr(super(NpuGraphConverter, self), fn)
            if is_builtin_callable(target) and not _is_binary_operator(target):
                return func(target, args, kwargs)
            args_meta, kwargs_meta = _unpack_meta(args, kwargs)
            fake_mode = detect_fake_mode(None)
            with fake_mode:
                meta_outputs = func(target, args_meta, kwargs_meta)
            args_npu, kwargs_npu = self._unpack_npu(args, kwargs)
            if all([is_zero_element_tensor(t) for t in flatten_meta_outputs(meta_outputs)]):
                npu_outputs = make_real_tensor_like(meta_outputs)
            #反推限制
            #reshape场景：存在动态shape，只能处理目标shape中的动态shape为，图输入的原始动态shape或该节点输入的动态shape
            #slice场景：当start，end及stride存在动态shape时无法支持，目前图模式下无法根据符号反推出需要切分的范围
            #transpose场景：暂无限制
            #broadcast场景：目前未支持，作为计算类节点走原路径
            elif is_view_optimize:
                npu_outputs = get_view_optimized_outputs(self._graph, target, args_npu, kwargs_npu, func, args_meta,
                                                         kwargs_meta, meta_outputs)
            else:
                npu_outputs = self._graph.parse_node(target, args_npu, kwargs_npu, meta_outputs)
            return self._get_value_pack(meta_outputs, npu_outputs)

        return inner

    @trace_print
    def placeholder(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any]) -> Any:
        meta_input = super().placeholder(target, args=args, kwargs=kwargs)
        npu_input = self._graph.parse_input(target, args, kwargs, meta_input)
        return ValuePack(meta_input, npu_input)

    @trace_print
    def call_function(self, target: Target, args: Tuple[Argument, ...], kwargs: Dict[str, Any]) -> Any:
        return self._wrap('call_function')(target, args, kwargs)

    @trace_print
    def call_method(self, target: Target, args: Tuple[Argument, ...], kwargs: Dict[str, Any]) -> Any:
        return self._wrap('call_method')(target, args, kwargs)

    @trace_print
    def call_module(self, target: Target, args: Tuple[Argument, ...], kwargs: Dict[str, Any]) -> Any:
        return self._wrap('call_module')(target, args, kwargs)

    @trace_print
    def output(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any]) -> Any:
        args_meta, kwargs_meta = _unpack_meta(args, kwargs)
        meta_output = super().placeholder(target, args=args_meta, kwargs=kwargs_meta)
        npu_output = self._graph.parse_output(
            target, args, kwargs, meta_output)
        return npu_output

    def _get_value_pack(self, meta_outputs, npu_outputs):
        if isinstance(npu_outputs, (tuple, list)):
            return [self._get_value_pack(k, v) for k, v in zip(meta_outputs, npu_outputs)]
        return ValuePack(meta_outputs, npu_outputs)


def _summary(v):
    if isinstance(v, torch.Tensor):
        return f'{type(v)}({v.size()}, {v.dtype}, contiguous={v.is_contiguous()})'
    return f'{type(v)}({v})'


def _optimize_fx(graph_module: torch.fx.GraphModule):
    # More optimization passes here
    graph_module = _optimize_sym_input(graph_module)
    logger.debug(f'after sym input optimization, graph is {graph_module.graph}')


def _optimize_sym_input(graph_module: torch.fx.GraphModule):
    logger.debug(f'before sym input optimization, graph is {graph_module.graph}')
    sym_input_list = []
    tensor_input_list = []
    for node in graph_module.graph.nodes:
        if node.op != "placeholder":
            continue
        if is_sym(node.meta['val']):
            sym_input_list.append(node)
        elif is_fake(node.meta['val']):
            tensor_input_list.append(node)
        else:
            # maybe int input, no need to process.
            pass

    for sym_node in sym_input_list:
        if sym_node.users == {}:
            continue
        for tensor_node in tensor_input_list:
            find_sym_in_tensor = False
            for i in range(len(tensor_node.meta['val'].size())):
                if str(sym_node.meta['val']) != str(tensor_node.meta['val'].size()[i]):
                    continue

                # find sym node is a dim of other fake tensor, replace it.
                with graph_module.graph.inserting_after(tensor_node):
                    sym_size_node = graph_module.graph.create_node(op="call_function", target=torch.ops.aten.sym_size,
                                                                   args=(tensor_node, i))
                    sym_node.replace_all_uses_with(sym_size_node, propagate_meta=True)
                    logger.debug(f'Replace node {sym_node} by inserting new node {sym_size_node}[op: {sym_size_node.op}'
                                 f', target: {sym_size_node.target}, meta: {sym_size_node.meta}].')
                find_sym_in_tensor = True
                break
            if find_sym_in_tensor:
                break

    graph_module.graph.lint()
    graph_module.recompile()
    return graph_module


_GLOBAL_GRAPH_ID = 0


def _next_unique_graph_id():
    global _GLOBAL_GRAPH_ID
    _GLOBAL_GRAPH_ID += 1
    return _GLOBAL_GRAPH_ID


class _NpuFxCompiler:
    def __init__(self, compiler_config: CompilerConfig) -> None:
        self.config = compiler_config

    @pretty_error_msg
    def __call__(self, gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor]):
        logger.info(f'compiler inputs')
        for i, inp in enumerate(example_inputs):
            logger.info(f'  input {i}: {inp}')
        logger.info(f'  graph: {gm.graph}')

        if self.config.debug.fx_summary.enabled:
            summarize_fx_graph(
                gm, example_inputs, self.config.debug.fx_summary.full_path("summary"))
            if self.config.debug.fx_summary.skip_compile:
                logger.warning(f'When summarizing FX Graph, npu compilation will be skipped, '
                               'and FALLBACK to EAGER execution to ensure the integrity of the analysis data. '
                               'Once the analysis is complete, please make sure to disable the summary config '
                               'to ensure that the graph is compiled and executed.')
                return gm

        with no_dispatch():
            mutable_gm = copy.deepcopy(gm)
        concrete_graph: ConcreteGraphBase = NpuGraphConverter(
            mutable_gm, graph=ConcreteGraph(self.config, name="graph_" + str(_next_unique_graph_id())),
            garbage_collect_values=False).run(*example_inputs)

        concrete_graph.optimize_graph_without_runtime(*example_inputs)

        if not self.config.export.export_mode:
            if self.config.debug.graph_dump.enabled:
                concrete_graph.dump(self.config.debug.graph_dump.full_path("dynamo_original_graph"))

        data_dumper = None
        if self.config.debug.data_dump.enabled:
            data_dumper = NpuFxDumper(gm, config=self.config.debug.data_dump)

        def inference(*args, npu_compiled_gm, original_gm, data_dumper: NpuFxDumper, **kwargs):
            with record_function("npu_fx_compiler inference"):
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug('runtime inputs')
                    for i, inp in enumerate(args):
                        logger.debug(f'  input {i}: {_summary(inp)}')
                    for k, v in kwargs.items():
                        logger.debug(f'  input {k}: {_summary(v)}')

                if data_dumper is not None:
                    logger.warning(f'When dumping data of FX Graph, npu run will be skipped, '
                                   'and FALLBACK to EAGER execution, once dump finished, please make sure to disable '
                                   'the data dump config to ensure that the graph is compiled and executed.')
                    compiled_result = data_dumper.run(*args, **kwargs)
                else:
                    compiled_result = npu_compiled_gm(*args, **kwargs)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug('runtime outputs')
                    for i, inp in enumerate(compiled_result):
                        logger.debug(f'  output {i}: {_summary(inp)}')

                return compiled_result

        return functools.partial(inference, npu_compiled_gm=concrete_graph, original_gm=gm, data_dumper=data_dumper)


def get_compiler(compiler_config: CompilerConfig = None):
    if compiler_config is None:
        compiler_config = CompilerConfig()
    return _NpuFxCompiler(compiler_config)


def npu_joint_graph_passes(graph):
    from torch._inductor.fx_passes.joint_graph import joint_graph_passes
    joint_graph_passes(graph)


def get_partition_fn(compiler_config: CompilerConfig):

    def partition_fn(graph: torch.fx.GraphModule, joint_inputs, **kwargs):
        npu_joint_graph_passes(graph)
        return default_partition(graph, joint_inputs, **kwargs)

    if compiler_config.experimental_config.npu_fx_pass:
        return partition_fn
    return default_partition


def wrap_compiler(compiler: Callable, compiler_config: CompilerConfig):
    @functools.wraps(compiler)
    def wrapped_compiler(
            gm: torch.fx.GraphModule,
            example_inputs: List[torch.Tensor],
            is_inference: bool
    ):
        if is_inference and compiler_config.experimental_config.npu_fx_pass:
            npu_joint_graph_passes(gm)
        return compiler(gm, example_inputs)

    @functools.wraps(compiler)
    def joint_compiler(
            gm: torch.fx.GraphModule,
            example_inputs: List[torch.Tensor]
    ):
        if compiler_config.experimental_config.npu_fx_pass:
            npu_joint_graph_passes(gm)
        return compiler(gm, example_inputs)

    fw_compiler = functools.partial(wrapped_compiler, is_inference=False)
    inference_compiler = functools.partial(wrapped_compiler, is_inference=True)
    return fw_compiler, inference_compiler, joint_compiler


def _npu_backend(gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor],
                 compiler_config: CompilerConfig = None, decompositions: Dict = {}):
    if compiler_config is None:
        compiler_config = CompilerConfig()
    compiler = get_compiler(compiler_config)
    fw_compiler, inference_compiler, joint_compiler = wrap_compiler(compiler, compiler_config)
    partition_fn = get_partition_fn(compiler_config)
    if compiler_config.experimental_config.aot_config_enable_joint_graph:
        output_loss_index = int(compiler_config.experimental_config.aot_config_output_loss_index.value)
        return aot_module_simplified_joint(gm, example_inputs,
                                           compiler=joint_compiler, decompositions=decompositions,
                                           output_loss_index=output_loss_index)
    keep_inference_input_mutations = bool(compiler_config.experimental_config.keep_inference_input_mutations)
    return aot_module_simplified(gm, example_inputs, fw_compiler=fw_compiler, bw_compiler=compiler,
                                 decompositions=decompositions, partition_fn=partition_fn,
                                 keep_inference_input_mutations=keep_inference_input_mutations,
                                 inference_compiler=inference_compiler)


def get_npu_backend(*, compiler_config: CompilerConfig = None, custom_decompositions: Dict = {}):
    if compiler_config is None:
        compiler_config = CompilerConfig()

    decompositions = get_decompositions(get_default_decompositions())
    decompositions.update(custom_decompositions)

    add_npu_patch(decompositions, compiler_config)

    return functools.partial(_npu_backend, compiler_config=compiler_config, decompositions=decompositions)