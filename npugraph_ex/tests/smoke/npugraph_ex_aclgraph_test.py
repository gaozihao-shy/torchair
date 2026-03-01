import unittest
import logging
import sympy

import torch
import torch.nn.functional as F
from torch import fx
from torch._dynamo.testing import same

import torch_npu
from torchair_st_utils import capture_logger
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

if __name__ == '__main__':
    unittest.main()