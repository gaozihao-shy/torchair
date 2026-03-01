import unittest
from unittest.mock import Mock
import logging
import sympy

import torch
import torch.nn.functional as F
from torch import fx

from npugraph_ex._acl_concrete_graph.utils import reconstruct_args_kwargs, WeakRef, LazyMessage
from npugraph_ex.core.utils import logger

logger.setLevel(logging.DEBUG)

class NpuGraphExAclGraphTest(unittest.TestCase):
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)

    def test_fx_node_shape_analysis(self):
        class Dim:
            def __init__(self, node: fx.Node):
                self.node = node

            def __repr__(self):
                return str(self.node.expr)

        def create_placeholder_node(graph, name, expr) -> fx.Node:
            node = graph.placeholder(name)
            node.expr = expr
            dim = Dim(node)
            return dim

        graph = fx.Graph()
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

        out_args, out_kwargs = reconstruct_args_kwargs(args, kwargs)
        self.assertTrue(_check_same_list(args, out_args))
        for key in {"tag2", "tag5", "tag6", "tag7", "tag8"}:
            self.assertTrue(_check_same_list(kwargs[key], out_kwargs[key]))
        for key in {"tag1"}:
            self.assertTrue(_check_same_tensor_meta(kwargs[key], out_kwargs[key]))
        for key in {"tag3", "tag40", "tag41", "tag42"}:
            self.assertTrue(kwargs[key] == out_kwargs[key])

    def test_weak_ref(self):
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
                cosine_sim_val = F.cosine_similarity(ref_out[idx], ori_list[idx])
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
                cosine_sim_val = F.cosine_similarity(ref_out[idx], ori_list[idx])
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

if __name__ == '__main__':
    unittest.main()