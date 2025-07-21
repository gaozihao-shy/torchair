from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from logging import raiseExceptions
from typing import List, Optional, Callable, Any, Dict, Tuple, Union
import functools
import logging
import pickle
import base64
import sys

import torch
from torch._inductor.utils import IndentedBuffer
from torch._subclasses.fake_tensor import is_fake
from torch.fx.node import Argument, Target
from torch.profiler import record_function
from yaml import serialize

try:
    from torch._dynamo.allowed_functions import is_builtin_callable
except ModuleNotFoundError:
    from torch._dynamo.trace_rules import is_builtin_callable

from torchair.configs.compiler_config import CompilerConfig
from torchair.core._concrete_graph import ConcreteGraphBase, ValuePack
from torchair.core.utils import logger
from torchair._acl_concrete_graph.acl_graph import have_sym_in_list, is_sym
from torchair._utils.path_manager import PathManager
from torchair._acl_concrete_graph.graph_pass import apply_event_closure_with_multi_stream
aten = torch.ops.aten


class AclConcreteGraph(ConcreteGraphBase):
    def __init__(self, config: Optional[CompilerConfig], name="graph", pool=None, stream=None,
                 capture_error_mode: str = "global", num_warmup_iters=0, serialized_model_def=None, meta_info=None,
                 meta_input_len=None, graph_node_is_sym=None, mutated_user_inputs=None, user_inputs_mapping=None):
        try:
            import torch_npu
        except ImportError as e:
            raise RuntimeError(
                "Couldn't import torch_npu. When the CompilerConfig.mode is reduce-overhead, "
                "it is necessary to use torch_npu.npu.NPUGraph(), so importing torch_npu is essential.") from e

        self._config = config or CompilerConfig()
        self._graph_name = name
        self._mempool = torch_npu.npu.graph_pool_handle() if pool is None else pool
        self._stream = stream
        self._capture_error_mode = capture_error_mode
        self._num_warmup_iters = num_warmup_iters

        self._captured = False
        self._fx_graph = None if serialized_model_def is None else self.load_graphmodule_from_str(serialized_model_def)
        self._meta_inputs = []
        self._meta_outputs = []
        self._mutated_user_inputs = mutated_user_inputs if mutated_user_inputs is not None else []
        self._user_inputs_mapping = user_inputs_mapping if user_inputs_mapping is not None else OrderedDict()
        self._unupdated_input_func = None
        self._updated_input_func = None
        self._updated_ops_param = None
        self._all_sym_input_idx = {}
        self._fx_input_names = []
        self._all_meta_tensor_input = {}
        self._meta_input_len = meta_input_len if meta_input_len is not None else 0
        self._graph_node_is_sym = graph_node_is_sym if graph_node_is_sym is not None else {}

        self._npugraph: Dict[str, Any] = {}
        self._replay_func: Dict[str, Callable] = {}
        self._capture_inputs: Dict[str, List[torch.Tensor]] = {}
        self._capture_outputs: Dict[str, List[torch.Tensor]] = {}
        self._meta_info = meta_info if meta_info is not None else {}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        fn_key = self.compile(*args, **kwargs)

        # input process
        for idx in self._user_inputs_mapping.values():
            if self._capture_inputs[fn_key][idx].data_ptr() != args[idx].data_ptr():
                self._capture_inputs[fn_key][idx].copy_(args[idx])

        # run
        with record_function("acl_graph_replay"):
            self._replay_func[fn_key](*args, **kwargs)

        # For in-place op, dynamo will transform it into a functionalized call and add copy_ node when setting
        # keep_inference_input_mutations=True, which may need data copy from capture input to user input (when tensor
        # address is different between capture and replay).
        for arg_name in self._mutated_user_inputs:
            if arg_name not in self._user_inputs_mapping:
                raise RuntimeError(f"{arg_name} is not in input args: {self._user_inputs_mapping.keys()}")
            idx = self._user_inputs_mapping[arg_name]
            if self._capture_inputs[fn_key][idx].data_ptr() != args[idx].data_ptr():
                logger.warning_once(f"Mutated input[{arg_name}]'s data_ptr is different between capture and replay. "
                                    f"This may call redundant copy. ")
                args[idx].copy_(self._capture_inputs[fn_key][idx])

        return self._capture_outputs[fn_key]

    @property
    def config(self):
        return self._config

    @property
    def graph(self):
        return self._npugraph

    @property
    def pool(self):
        return self._mempool

    @property
    def stream(self):
        return self._stream

    @property
    def capture_error_mode(self):
        return self._capture_error_mode

    @property
    def num_warmup_iters(self):
        return self._num_warmup_iters

    @property
    def fx_graph(self):
        return self._fx_graph

    def save_fx_graph(self, graph_module: torch.fx.GraphModule):
        if self._fx_graph is None:
            self._fx_graph = graph_module

    @contextmanager
    def context(self):
        # TO DO: add device context manager for acl graph
        try:
            yield
        finally:
            pass

    @contextmanager
    def converter_context(self, *, node):
        try:
            yield
        finally:
            pass

    def dump(self, path: str):
        if path is None:
            raise RuntimeError("Path is none, please report a bug.")
        if not path.endswith('.py'):
            raise NotImplementedError(
                f"Graph dump for aclGraph only support 'py' type, but got: {self.config.debug.graph_dump.type.value}."
                f"Please check compile config setting: config.debug.graph_dump.type")
        else:
            PathManager.check_path_writeable_and_safety(path)
            with open(path, "w+") as f:
                f.write(self.fx_graph.print_readable(False))

    def codegen(self, gm: torch.fx.GraphModule ,extend_config, enable_cache=False):
        from torch._inductor.utils import IndentedBuffer
        if self._config.experimental_config.enable_ref_data or self.config.export.export_mode \
                or self.config.aoe_config.aoe_mode.value is not None:
            logger.info(f'Unsupported codegen for graph with config enable_ref_data or export_mode or aoe_mode.')
            return None

        head = IndentedBuffer()
        head.splice('''
            import torch
            from torch.utils._mode_utils import no_dispatch
            import torch_npu
            import copy
            import os
            import numpy
            from typing import List, Optional, Callable, Any, Dict, Tuple, Union
            from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
            from torchair.configs.compiler_config import CompilerConfig
            from torchair.core._concrete_graph import ConcreteGraphBase
            from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
            from torch.fx.passes.shape_prop import TensorMetadata
            from collections import OrderedDict
            ''')
        head.writelines(['', f'serialized_fx_graph = {self.save_graphmodule_to_str(gm)}',
                         f'meta_info = {dict(self._meta_info)}', f'meta_input_len = {self.get_update_meta_input_len()}',
                         f'graph_node_is_sym = {self.get_graph_node_has_sym()}',
                         f'mutated_user_inputs = {self.get_mutated_user_inputs()}',
                         f'user_inputs_mapping = {self.get_user_inputs_mapping()}'])
        config_code = self._codegen_config()
        head.splice(config_code)
        head.writelines(['',
                         'acl_graph = AclConcreteGraph(config, serialized_model_def=serialized_fx_graph, meta_info=meta_info, meta_input_len=meta_input_len, graph_node_is_sym=graph_node_is_sym, mutated_user_inputs=mutated_user_inputs, user_inputs_mapping=user_inputs_mapping)'])
        head.splice(f'''
        def _update_gm_with_example_inputs(graph: AclConcreteGraph):
            from torch.fx.passes.fake_tensor_prop import FakeTensorProp
            new_mode = FakeTensorMode()
            for inp in __example_inputs:
                if not isinstance(inp, torch.Tensor):
                    continue
                if isinstance(inp, torch._subclasses.fake_tensor.FakeTensor):
                    new_mode = inp.fake_mode
                    break
            
            FakeTensorProp(graph.fx_graph, mode=new_mode).propagate_cont_convert_inputs(*__example_inputs)
            return graph.fx_graph
            
        acl_graph.save_fx_graph(_update_gm_with_example_inputs(acl_graph))
        ''')
        kernel = IndentedBuffer()
        kernel.writelines(['', f'def kernel(*args):'])
        with kernel.indent():
            kernel.writelines(['return acl_graph(*args)'])

        code = IndentedBuffer()
        code.splice(head)
        code.splice(kernel)
        return code.getvalue()

    def optimize_graph_without_runtime(self, *sample_args):
        logger.debug('before graph optimization, graph is %s', self.fx_graph.graph)
        multi_stream_enabled = apply_event_closure_with_multi_stream(self.fx_graph)
        logger.debug('after apply_stream_event_closure optimization, '
                     'multi_stream_enabled is %s, graph is %s.', multi_stream_enabled, self.fx_graph.graph)
        # graph optimization passes here
        # Note: this pass need sample args to run in FakeTensor mode, any pass modifies ops without meta registration
        # should run after it.
        if not (multi_stream_enabled or self.config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass):
            logger.debug("Start to process reinplace inplaceable ops fx pass for graph: %s", id(self.fx_graph))
            from torchair._acl_concrete_graph.graph_pass import _reinplace_inplaceable_ops_pass
            _reinplace_inplaceable_ops_pass(self.fx_graph, *sample_args)

        from torchair._acl_concrete_graph.acl_graph import replace_dynamic_workspace_ops, _find_mutated_user_inputs
        replace_dynamic_workspace_ops(self.fx_graph, self._meta_inputs)

        # Note: this will modify mutated input ops in fx graph, should be executed LAST.
        if not (multi_stream_enabled or self.config.debug.aclgraph.disable_reinplace_input_mutated_ops_pass):
            logger.debug("Start to process reinplace input mutated ops fx pass for graph: %s", id(self.fx_graph))
            from torchair._acl_concrete_graph.graph_pass import _reinplace_input_mutated_ops
            _reinplace_input_mutated_ops(self.fx_graph)

        # find mutated inputs after graph optimization passes
        self._mutated_user_inputs = _find_mutated_user_inputs(self.fx_graph)
        self._graph_node_is_sym = self._graph_node_has_sym(self.fx_graph)
        logger.debug('find mutated user inputs: %s', self._mutated_user_inputs)
        logger.debug('after graph optimization, graph is %s', self.fx_graph.graph)

        if self.config.debug.graph_dump.enabled:
            self.dump(self.config.debug.graph_dump.full_path(f"dynamo_optimized_{self._graph_name}"))

    def compile(self, *args: Any, **kwargs: Any):
        if not self._captured:
            # warm up before capture
            with record_function("acl_graph_warm_up"):
                for _ in range(self.num_warmup_iters):
                    self.fx_graph(*args, **kwargs)
                    torch.npu.synchronize()

            from torchair._acl_concrete_graph.acl_graph import get_unupdated_input_fn, get_updated_ops_fn
            self._unupdated_input_func = get_unupdated_input_fn(self.fx_graph, self._graph_node_is_sym)
            self._updated_input_func, self._updated_ops_param = get_updated_ops_fn(self.fx_graph, self._meta_inputs,
                                                                                   self._meta_input_len)
            self._captured = True

        # get graph key based on unupdated sym input shape or value
        graph_key = self._unupdated_input_func(*args, **kwargs)
        if graph_key in self.graph.keys():
            logger.debug('Find captured acl graph for graph key {%s} with graph id {%s}.',
                         graph_key, id(self.graph[graph_key]))
            return graph_key

        # start capture aclgraph
        with record_function("acl_graph_capture"):
            import torch_npu
            self.graph[graph_key] = torch_npu.npu.NPUGraph()
            logger.debug('No find captured acl graph for graph key {%s}, '
                         'start to capture fx graph[id: %s] to AclGraph[id: %s].',
                         graph_key, id(self.fx_graph), id(self.graph[graph_key]))

            self._capture_inputs[graph_key] = args
            self.capture(graph_key, *args, **kwargs)

        return graph_key

    def capture(self, graph_key, *args: Any, **kwargs: Any):
        from torchair._acl_concrete_graph.acl_graph import (UpdatedNodeCaptureInterp, CapturedGraphUpdateAndReplay)
        captured_interpreter = UpdatedNodeCaptureInterp(self.fx_graph, self._updated_ops_param)

        import torch_npu
        with torch_npu.npu.graph(self.graph[graph_key], pool=self.pool, stream=self.stream,
                                 capture_error_mode=self.capture_error_mode):
            self._capture_outputs[graph_key] = captured_interpreter.run(*args, **kwargs)
        updated_node_infos = captured_interpreter.captured_node_infos
        logger.info('Success to capture fx graph[id: %s], and the updated node num is {%s}. '
                    'Start to run AclGraph[id: %s] with graph key %s.',
                    id(self.fx_graph), len(updated_node_infos), id(self.graph[graph_key]), graph_key)

        # gen run func
        self._replay_func[graph_key] = CapturedGraphUpdateAndReplay(self.graph[graph_key],
                                                                    self._updated_input_func,
                                                                    updated_node_infos)
        logger.debug('In graph {%s}, all the non parameter tensor input index list is: {%s}.',
                     id(self.fx_graph), self._user_inputs_mapping.values())

    def parse_symlist(self, syms):
        npu_syms = []
        for sym in syms:
            if isinstance(sym, ValuePack):
                npu_syms.append(sym.npu)
            else:
                if not isinstance(sym, int):
                    raise RuntimeError(f"Unsupported case with non constant value [{sym}] in sym_list [{syms}].")
                npu_syms.append(sym)
        if all([isinstance(sym, int) for sym in npu_syms]):
            return npu_syms

        logger.debug("Node inputs have symbol[%s] in acl graph.", npu_syms)
        return npu_syms

    def parse_input(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        self._meta_inputs.append(meta_outputs)
        self._update_meta_input_len()
        self._fx_input_names.append(target)
        # Lazy check for int/sym inputs
        if isinstance(meta_outputs, torch.Tensor):
            if not isinstance(meta_outputs, torch.nn.Parameter):
                self._user_inputs_mapping.setdefault(target, len(self._meta_inputs) - 1)
        # save index of symInt to self._all_sym_input_idx(dict{symbolic_expr: index})
        if is_sym(meta_outputs):
            self._all_sym_input_idx[(meta_outputs).node.expr] = len(self._meta_inputs) - 1
        else:
            if not isinstance(meta_outputs, torch.Tensor):
                raise AssertionError("meta_outputs must be instance of torch.Tensor")
            self._all_meta_tensor_input[len(self._meta_inputs) - 1] = meta_outputs
        return meta_outputs

    def parse_node(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        # do some optimization in fx for some ops

        return target(*args, **kwargs)

    def parse_output(self, target: 'Target', args: Tuple[Argument, ...], kwargs: Dict[str, Any], meta_outputs: Any):
        if not (isinstance(args, (list, tuple)) and len(args) == 1):
            raise RuntimeError(f"Unsupported case in AclGraph: for output node with args: [{args}].")

        args = args[0]
        for arg in args:
            self._meta_outputs.append(arg.meta)

        return meta_outputs

    def _codegen_config(self):
        from torch._inductor.utils import IndentedBuffer
        from torchair.configs.compiler_config import _get_all_leaf_properties

        _dict_config_value = dict(_get_all_leaf_properties(self._config))
        config_code = IndentedBuffer()
        config_code.writelines(['', f'config = CompilerConfig()'])
        for k, v in _dict_config_value.items():
            config_code.writeline(f'config.{k} = {v}')

        return config_code.getvalue()


    def _update_meta_input_len(self):
        self._meta_input_len = len(self._meta_inputs)

    def _graph_node_has_sym(self, gm: torch.fx.GraphModule):
        node_has_sym = {}
        for node in gm.graph.nodes:
            if node.op != "placeholder":
                continue
            node_meta = node.meta['val']
            node_has_sym[node.name] = have_sym_in_meta(node_meta)
        return node_has_sym

    def get_update_meta_input_len(self):
        return self._meta_input_len

    def get_graph_node_has_sym(self):
        return self._graph_node_is_sym

    def get_mutated_user_inputs(self):
        return self._mutated_user_inputs

    def get_user_inputs_mapping(self):
        return self._user_inputs_mapping

    def save_graphmodule_to_str(self, gm: torch.fx.GraphModule=None):
        serialized_to_str = ""
        if gm is not None:
            self._fx_graph = gm

        if isinstance(self.fx_graph, torch.fx.GraphModule):
            reduce_data = self.fx_graph.__reduce__()
            data = (reduce_data, self.fx_graph.state_dict())
            try:
                serialized_to_str = pickle.dumps(data)
            except Exception as e:
                logger.warning(f"Faild to serialize fx graph, error msg: {e}")

        return serialized_to_str

    def load_graphmodule_from_str(self, serialized_str: str):
        reduce_data, state_dict = pickle.loads(serialized_str)
        callable_fn, args = reduce_data
        gm = callable_fn(*args)
        gm.load_state_dict(state_dict)
        gm.recompile()

        return gm