import unittest
from unittest.mock import Mock
import logging
import sympy

import torch

from npugraph_ex.core.utils import logger

logger.setLevel(logging.DEBUG)

class NpuGraphExAclGraphTest(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)

    def test_fx_node_shape_analysis(self):
        class Dim:
            def __init__(self, node: torch.fx.Node):
                self.node = node

            def __repr__(self):
                return str(self.node.expr)

        def create_placeholder_node(graph, name, expr) -> torch.fx.Node:
            node = graph.placeholder(name)
            node.expr = expr
            dim = Dim(node)
            return dim

        graph = torch.fx.Graph()
        sym_nodes = {}
        sym_int3 = sympy.Integer(3)
        sym_nodes[sym_int3] = create_placeholder_node(graph, "arg0_1", sym_int3)
        sym_str1 = sympy.symbols('s1')
        sym_nodes[sym_str1] = create_placeholder_node(graph, "arg1_1", sym_str1)
        sym_str2 = sympy.symbols('s2')
        sym_nodes[sym_str2] = create_placeholder_node(graph, "arg2_1", sym_str2)
        sym_float3 = sympy.Float(3.14)
        sym_nodes[sym_float3] = create_placeholder_node(graph, "arg3_1", sym_float3)
        sym_bool1 = sympy.true
        sym_nodes[sym_bool1] = create_placeholder_node(graph, "arg4_1", sym_bool1)

        from npugraph_ex._acl_concrete_graph.acl_graph import construct_fx_node_shape

        ori_shape_list = [1, 2, sym_nodes[sym_int3], sym_nodes[sym_str1], sym_nodes[sym_str2]]
        out_shape = construct_fx_node_shape(ori_shape_list, sym_nodes, 0)
        out_shape = [str(ss) for ss in out_shape]
        target_shape = [1, 2, 3, sym_str1, sym_str2]
        target_shape = [str(ss) for ss in target_shape]
        self.assertTrue(target_shape == out_shape)

    def test_reconstruct_args_kwargs(self):
        def _check_same_tensor_meta(x, y):
            if (list(x.shape) != list(y.shape)) or (
                    x.stride() != y.stride()) or (
                    x.device != y.device):
                return False
            else:
                return True

        def _check_same_list(list_x, list_y):
            if len(list_x) != len(list_y):
                return False

            res = []
            for idx, x_i in enumerate(list_x):
                if isinstance(x_i, torch.Tensor):
                    res.append(_check_same_tensor_meta(x_i, list_y[idx]))
                else:
                    res.append(x_i == list_y[idx])
            return all(res)

        args = [
            torch.randn([2, 3, 4, 5], dtype=torch.float16),
            torch.ones([2, 3, 4]).transpose(0, 1),
            torch.zeros([3, 24])[1:],
        ]

        kwargs = {
            "tag1": torch.randn(3, 4, 5),
            "tag2": [torch.empty([2, 3]), torch.empty([3, 4])],
            "tag3": "tag3_value",
            "tag40": 4,
            "tag41": 4.1,
            "tag42": False,
            "tag5": [2, 3, 4],
            "tag6": (True, 6.0),
            "tag7": (torch.empty([2, 3]), torch.empty([3, 4])),
            "tag8": [[2, 3], torch.empty([3, 4])],
        }

        from npugraph_ex._acl_concrete_graph.utils import reconstruct_args_kwargs

        out_args, out_kwargs = reconstruct_args_kwargs(args, kwargs)
        self.assertTrue(_check_same_list(args, out_args))
        for key in {"tag2", "tag5", "tag6", "tag7", "tag8"}:
            self.assertTrue(_check_same_list(kwargs[key], out_kwargs[key]))
        for key in {"tag1"}:
            self.assertTrue(_check_same_tensor_meta(kwargs[key], out_kwargs[key]))
        for key in {"tag3", "tag40", "tag41", "tag42"}:
            self.assertTrue(kwargs[key] == out_kwargs[key])

    def test_weak_ref(self):
        from npugraph_ex._acl_concrete_graph.utils import WeakRef

        a = torch.randn(2, 3)
        b = torch.randn(4, 5)
        c = 1.0
        d = ["x", "y", "z"]

        ori_list = [a, b, c, d]
        weak_ref_list = [WeakRef(itr) for itr in ori_list]

        # check weak ref when all objs are alive
        ref_out = [ref() for ref in weak_ref_list]
        for idx, ref_i in enumerate(ref_out):
            if isinstance(ref_i, torch.Tensor):
                cosine_sim_val = torch.nn.functional.cosine_similarity(ref_out[idx], ori_list[idx])
                self.assertTrue(cosine_sim_val.min().item() >= 0.9999)
            else:
                self.assertTrue(ref_out[idx] == ori_list[idx])
        del ref_out

        a2 = torch.randn(3, 2)
        ori_list[0] = a2
        weak_ref_list[0].swap_weakref(a2)

        # check weak ref when some weak obj swap
        ref_out = [ref() for ref in weak_ref_list]
        for idx, ref_i in enumerate(ref_out):
            if isinstance(ref_i, torch.Tensor):
                cosine_sim_val = torch.nn.functional.cosine_similarity(ref_out[idx], ori_list[idx])
                self.assertTrue(cosine_sim_val.min().item() >= 0.9999)
            else:
                self.assertTrue(ref_out[idx] == ori_list[idx])
        del ref_out

        del a, b, c, d, a2
        del ori_list
        # check weak ref when some all objs are dead
        ref_out = [ref() for ref in weak_ref_list]
        self.assertTrue(ref_out[0] is None)
        self.assertTrue(ref_out[1] is None)
        self.assertTrue(ref_out[2] == 1.0)
        self.assertTrue(ref_out[3] == ["x", "y", "z"])

    def test_lazy_message(self):
        from npugraph_ex._acl_concrete_graph.utils import LazyMessage

        mock_func1 = Mock(return_value="test_func1")
        lazy_message = LazyMessage(mock_func1, "arg1", "arg2")
        logger.debug("Debug message : %s", lazy_message)
        mock_func1.assert_called_once_with("arg1", "arg2")

        mock_func2 = Mock(return_value="test_func2")
        logger.setLevel(logging.INFO)
        lazy_message = LazyMessage(mock_func2, "arg1", "arg2")
        logger.debug("Debug message : %s", lazy_message)
        mock_func2.assert_not_called()

        logger.setLevel(logging.DEBUG)

    def test_process_kwargs_options(self):
        from npugraph_ex.configs.npugraphex_config import _NpuGraphExConfig, _process_kwargs_options
        from npugraph_ex.configs.compiler_config import CompilerConfig
        from npugraph_ex.configs._option_base import CallableValue

        config = CompilerConfig()
        graph_pool = torch.npu.graph_pool_handle()

        def _custom_pre_fn(gm, example_inputs, compile_config: CompilerConfig):
            return None

        def _custom_post_fn(gm, example_inputs, compile_config: CompilerConfig):
            return None

        test_kwargs = {
            "options": {
                "static_kernel_compile": False,
                "inplace_pass": False,
                "input_inplace_pass": False,
                "remove_noop_ops": False,
                "force_eager": False,
                "pattern_fusion_pass": False,
                "clone_input": False,
                "frozen_parameter": False,
                "post_grad_custom_pre_pass": _custom_pre_fn,
                "post_grad_custom_post_pass": _custom_post_fn,
                "use_graph_pool": graph_pool,
                "reuse_graph_pool_in_same_fx": False,
                "capture_limit": 64,
                "clone_output": False,
                "dump_tensor_data": False,
                "data_dump_stage": "optimized",
                "data_dump_dir": "./"
            }
        }

        _process_kwargs_options(config, test_kwargs)

        assert config.experimental_config.aclgraph._aclnn_static_shape_kernel.value == '0'
        assert config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass.value == '1'
        assert config.debug.aclgraph.disable_reinplace_input_mutated_ops_pass.value == '1'
        assert config.experimental_config.remove_noop_ops.value == '0'
        assert config.debug.run_eagerly.value == '0'
        assert config.experimental_config.pattern_fusion_pass.value == '0'
        assert config.experimental_config.frozen_parameter.value == '0'
        assert isinstance(config.post_grad_custom_pre_pass, CallableValue)
        assert isinstance(config.post_grad_custom_post_pass, CallableValue)
        assert config.aclgraph_config.use_custom_pool is not None
        assert config.debug.aclgraph.disable_mempool_reuse_in_same_fx.value == '1'
        assert config.debug.aclgraph.static_capture_size_limit.value == '64'
        assert config.debug.aclgraph.enable_output_clone.value == '0'

        assert _NpuGraphExConfig.static_kernel_compile is False
        assert _NpuGraphExConfig.inplace_pass is False
        assert _NpuGraphExConfig.input_inplace_pass is False
        assert _NpuGraphExConfig.remove_noop_ops is False
        assert _NpuGraphExConfig.force_eager is False
        assert _NpuGraphExConfig.pattern_fusion_pass is False
        assert _NpuGraphExConfig.clone_input is False
        assert _NpuGraphExConfig.frozen_parameter is False
        assert _NpuGraphExConfig.post_grad_custom_pre_pass is _custom_pre_fn
        assert _NpuGraphExConfig.post_grad_custom_post_pass is _custom_post_fn
        assert _NpuGraphExConfig.use_graph_pool is graph_pool
        assert _NpuGraphExConfig.reuse_graph_pool_in_same_fx is False
        assert _NpuGraphExConfig.capture_limit == 64
        assert _NpuGraphExConfig.clone_output is False
        assert _NpuGraphExConfig.dump_tensor_data is False
        assert _NpuGraphExConfig.data_dump_stage == 'optimized'
        assert _NpuGraphExConfig.data_dump_dir == './'

        options_dict = _NpuGraphExConfig.as_dict()
        assert options_dict["static_kernel_compile"] is False
        assert options_dict["inplace_pass"] is False
        assert options_dict["input_inplace_pass"] is False
        assert options_dict["remove_noop_ops"] is False
        assert options_dict["force_eager"] is False
        assert options_dict["clone_input"] is False
        assert options_dict["frozen_parameter"] is False
        assert options_dict["post_grad_custom_pre_pass"] is _custom_pre_fn
        assert options_dict["post_grad_custom_post_pass"] is _custom_post_fn
        assert options_dict["use_graph_pool"] is graph_pool
        assert options_dict["reuse_graph_pool_in_same_fx"] is False
        assert options_dict["capture_limit"] == 64
        assert options_dict["clone_output"] is False
        assert options_dict["dump_tensor_data"] is False
        assert options_dict["data_dump_stage"] == 'optimized'
        assert options_dict["data_dump_dir"] == './'


    def test_process_kwargs_options_invalid_option(self):
        from npugraph_ex.configs.npugraphex_config import _process_kwargs_options
        from npugraph_ex.configs.compiler_config import CompilerConfig
        config = CompilerConfig()

        test_kwargs = {
            "options": {
                "inplace_pass": 'test',
                "input_inplace_pass": 'test',
                "reuse_graph_pool_in_same_fx": 'test'
            }
        }

        try:
            _process_kwargs_options(config, test_kwargs)
        except Exception as e:
            assert str(e).__contains__(
                "(type: <class 'str'>) not in optional list [True, False] (type: <class 'bool'>)")

if __name__ == '__main__':
    unittest.main()