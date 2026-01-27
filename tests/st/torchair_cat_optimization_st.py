"""
Cat optimization pass system tests.

Tests the optimize_cat_with_out_tensor pass functionality, including:
1. First-axis concatenation optimization (same stream)
2. Cross-stream with event synchronization scenarios
3. Various unsupported scenarios that should be skipped
"""

import sys
import logging
import unittest
from functorch import make_fx

import torch
import _privateuse1_backend

import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger
from torchair._acl_concrete_graph.cat_optimization import optimize_cat_with_out_tensor
from torchair._utils.graph_utils import add_stream_label_to_node_meta

from torchair_st_stub_aclgraph_utils import (
    StubNpu,
    patch_ops_npu_module,
    patch_torch_point_npu_module,
    patch_torch_npu_module,
)
from torchair_st_utils import generate_faked_module, create_cat_optimization_pass_wrapper
from packaging import version

logger.setLevel(logging.DEBUG)

npu_device = _privateuse1_backend.npu_device()
torch.utils.rename_privateuse1_backend("npu")
torch._register_device_module('npu', generate_faked_module())


class CatOptimizationSt(unittest.TestCase):
    """Cat optimization pass system tests."""
    
    def __init__(self, methodName='runTest'):
        super().__init__(methodName)
        self.original_npu_module = None
        self.original_torch_point_npu_module = None
        self.original_torch_npu_module = None
        self.stub_module = StubNpu()

    def setUp(self) -> None:
        self.original_npu_module = patch_ops_npu_module(self.stub_module)
        self.original_torch_point_npu_module = patch_torch_point_npu_module(self.stub_module)
        self.original_torch_npu_module = patch_torch_npu_module(self.stub_module)
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        self.call_bak = AclConcreteGraph.__call__
        return super().setUp()

    def tearDown(self) -> None:
        torch.ops.npu = self.original_npu_module
        torch.npu = self.original_torch_point_npu_module
        sys.modules['torch_npu'] = self.original_torch_npu_module
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = self.call_bak
        return super().tearDown()

    def test_cat_optimization_basic(self):
        """Test basic cat optimization: cat replaced with empty + slice + out operations."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        def assert_cat_optimization_success(graph_before, graph_after):
            """Verify that cat was replaced with empty + slice + out operations."""
            cat_found_before = False
            cat_found_after = False
            empty_found_after = False
            slice_found_after = False
            out_ops_found_after = False
            
            # Check graph before optimization
            for node in graph_before.graph.nodes:
                if node.op == "call_function":
                    if node.target == torch.ops.aten.cat.default:
                        cat_found_before = True
                        break
            
            # Check graph after optimization
            for node in graph_after.graph.nodes:
                if node.op == "call_function":
                    if node.target == torch.ops.aten.cat.default:
                        cat_found_after = True
                    if node.target == torch.ops.aten.empty.memory_format:
                        empty_found_after = True
                    if node.target == torch.ops.aten.slice.Tensor:
                        slice_found_after = True
                    # Check for operations with 'out' in kwargs
                    if node.kwargs and 'out' in node.kwargs:
                        out_ops_found_after = True
            
            # Cat optimization should succeed: cat removed, empty+slice+out ops added
            if cat_found_before:
                self.assertFalse(
                    cat_found_after,
                    "cat node should be removed after optimization"
                )
                self.assertTrue(
                    empty_found_after,
                    "empty.memory_format node should be created after optimization"
                )
                self.assertTrue(
                    slice_found_after,
                    "slice.Tensor node should be created after optimization"
                )
                self.assertTrue(
                    out_ops_found_after,
                    "operations with .out parameter should be created after optimization"
                )

        x = torch.randn(8, dtype=torch.float32)
        
        # Use make_fx to trace the graph
        traced = make_fx(f, tracing_mode="fake")(x)
        add_stream_label_to_node_meta(traced)
        
        # Apply optimization
        optimized = optimize_cat_with_out_tensor(traced)
        
        # Verify graph transformation
        assert_cat_optimization_success(traced, optimized)
        
        # Verify result correctness
        result = optimized(x)
        expected = torch.cat([x.exp(), x.exp()], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_multiple_inputs(self):
        """Test cat optimization with multiple inputs (3 inputs)."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            output3 = x.exp()
            result = torch.cat([output1, output2, output3], dim=0)
            return result

        def assert_multiple_inputs_optimization(graph_before, graph_after):
            """Verify optimization with multiple inputs creates correct number of slices."""
            cat_nodes_before = [n for n in graph_before.graph.nodes 
                               if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            cat_nodes_after = [n for n in graph_after.graph.nodes 
                              if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            
            slice_nodes_after = [n for n in graph_after.graph.nodes 
                               if n.op == "call_function" and n.target == torch.ops.aten.slice.Tensor]
            
            empty_nodes_after = [n for n in graph_after.graph.nodes 
                                if n.op == "call_function" and n.target == torch.ops.aten.empty.memory_format]
            
            if len(cat_nodes_before) > 0:
                # Should have one empty node
                self.assertEqual(len(empty_nodes_after), 1, 
                               "Should have exactly one empty node")
                # Should have multiple slice nodes (one per input)
                cat_node = cat_nodes_before[0]
                num_inputs = len(cat_node.args[0]) if cat_node.args else 0
                self.assertGreaterEqual(len(slice_nodes_after), num_inputs,
                                      f"Should have at least {num_inputs} slice nodes")
                # Cat should be removed
                self.assertEqual(len(cat_nodes_after), 0,
                               "Cat node should be removed")

        x = torch.randn(8, dtype=torch.float32)
        
        traced = make_fx(f, tracing_mode="fake")(x)
        add_stream_label_to_node_meta(traced)
        optimized = optimize_cat_with_out_tensor(traced)
        
        assert_multiple_inputs_optimization(traced, optimized)
        
        result = optimized(x)
        expected = torch.cat([x.exp(), x.exp(), x.exp()], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_skip_non_first_dim(self):
        """Test that cat optimization is skipped for non-first dimension concatenation."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            result = torch.cat([output1, output2], dim=1)
            return result

        def assert_optimization_skipped(graph_before, graph_after):
            """Verify that optimization was skipped for dim != 0."""
            cat_nodes_before = [n for n in graph_before.graph.nodes 
                               if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            cat_nodes_after = [n for n in graph_after.graph.nodes 
                              if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            
            # Cat node should still exist (optimization skipped)
            self.assertEqual(len(cat_nodes_before), len(cat_nodes_after),
                           "Cat node should still exist when dim != 0")

        x = torch.randn(2, 8, dtype=torch.float32)
        
        traced = make_fx(f, tracing_mode="fake")(x)
        add_stream_label_to_node_meta(traced)
        optimized = optimize_cat_with_out_tensor(traced)
        
        assert_optimization_skipped(traced, optimized)
        
        result = optimized(x)
        expected = torch.cat([x.exp(), x.exp()], dim=1)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_skip_no_out_variant(self):
        """Test that cat optimization is skipped when upstream ops don't support .out variant."""
        def f(x):
            # view doesn't support .out variant
            output1 = x.view(-1)
            output2 = x.view(-1)
            result = torch.cat([output1, output2], dim=0)
            return result

        def assert_optimization_skipped(graph_before, graph_after):
            """Verify that optimization was skipped when ops don't support .out variant."""
            cat_nodes_before = [n for n in graph_before.graph.nodes 
                               if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            cat_nodes_after = [n for n in graph_after.graph.nodes 
                              if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            
            # Cat node should still exist (optimization skipped)
            self.assertEqual(len(cat_nodes_before), len(cat_nodes_after),
                           "Cat node should still exist when ops don't support .out variant")

        x = torch.randn(8, dtype=torch.float32)
        
        traced = make_fx(f, tracing_mode="fake")(x)
        add_stream_label_to_node_meta(traced)
        optimized = optimize_cat_with_out_tensor(traced)
        
        assert_optimization_skipped(traced, optimized)
        
        result = optimized(x)
        expected = torch.cat([x.view(-1), x.view(-1)], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_different_ops(self):
        """Test cat optimization with different upstream operations."""
        def f(x):
            output1 = x.exp()
            output2 = x.sin()
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        traced = make_fx(f, tracing_mode="fake")(x)
        add_stream_label_to_node_meta(traced)
        optimized = optimize_cat_with_out_tensor(traced)
        
        result = optimized(x)
        expected = torch.cat([x.exp(), x.sin()], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_complex_shape(self):
        """Test cat optimization with complex shapes (2D tensor)."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(3, 4, dtype=torch.float32)
        
        traced = make_fx(f, tracing_mode="fake")(x)
        add_stream_label_to_node_meta(traced)
        optimized = optimize_cat_with_out_tensor(traced)
        
        result = optimized(x)
        expected = torch.cat([x.exp(), x.exp()], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_with_compile(self):
        """Test cat optimization through torch.compile integration."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        def assert_cat_optimization_success(graph_before, graph_after):
            """Verify that cat was replaced with empty + slice + out operations."""
            cat_found_before = False
            cat_found_after = False
            empty_found_after = False
            slice_found_after = False
            out_ops_found_after = False
            
            # Check graph before optimization
            for node in graph_before.graph.nodes:
                if node.op == "call_function":
                    if node.target == torch.ops.aten.cat.default:
                        cat_found_before = True
                        break
            
            # Check graph after optimization
            for node in graph_after.graph.nodes:
                if node.op == "call_function":
                    if node.target == torch.ops.aten.cat.default:
                        cat_found_after = True
                    if node.target == torch.ops.aten.empty.memory_format:
                        empty_found_after = True
                    if node.target == torch.ops.aten.slice.Tensor:
                        slice_found_after = True
                    # Check for operations with 'out' in kwargs
                    if node.kwargs and 'out' in node.kwargs:
                        out_ops_found_after = True
            
            # Cat optimization should succeed: cat removed, empty+slice+out ops added
            if cat_found_before:
                self.assertFalse(
                    cat_found_after,
                    "cat node should be removed after optimization"
                )
                self.assertTrue(
                    empty_found_after,
                    "empty.memory_format node should be created after optimization"
                )
                self.assertTrue(
                    slice_found_after,
                    "slice.Tensor node should be created after optimization"
                )
                self.assertTrue(
                    out_ops_found_after,
                    "operations with .out parameter should be created after optimization"
                )

        # Setup wrapper - replace the pass function in cat_optimization module
        from torchair._acl_concrete_graph import cat_optimization
        wrapped_cat_opt = create_cat_optimization_pass_wrapper(assert_cat_optimization_success)
        
        # Save original and replace
        original_cat_opt = cat_optimization.optimize_cat_with_out_tensor
        cat_optimization.optimize_cat_with_out_tensor = wrapped_cat_opt
        
        try:
            config = CompilerConfig()
            config.mode = "reduce-overhead"
            config.debug.run_eagerly = True
            aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

            model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
            x = torch.randn(8, dtype=torch.float32)
            result = model(x)
            
            expected = torch.cat([x.exp(), x.exp()], dim=0)
            self.assertTrue(torch.allclose(result, expected, atol=1e-5))
        finally:
            # Restore original
            cat_optimization.optimize_cat_with_out_tensor = original_cat_opt
    
    def test_cat_optimization_with_compile_multiple_inputs(self):
        """Test cat optimization with multiple inputs through torch.compile."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            output3 = x.exp()
            result = torch.cat([output1, output2, output3], dim=0)
            return result

        def assert_multiple_inputs_optimization(graph_before, graph_after):
            """Verify optimization with multiple inputs creates correct number of slices."""
            cat_nodes_before = [n for n in graph_before.graph.nodes 
                               if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            cat_nodes_after = [n for n in graph_after.graph.nodes 
                              if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
            
            slice_nodes_after = [n for n in graph_after.graph.nodes 
                               if n.op == "call_function" and n.target == torch.ops.aten.slice.Tensor]
            
            empty_nodes_after = [n for n in graph_after.graph.nodes 
                                if n.op == "call_function" and n.target == torch.ops.aten.empty.memory_format]
            
            if len(cat_nodes_before) > 0:
                # Should have one empty node
                self.assertEqual(len(empty_nodes_after), 1, 
                               "Should have exactly one empty node")
                # Should have multiple slice nodes (one per input)
                cat_node = cat_nodes_before[0]
                num_inputs = len(cat_node.args[0]) if cat_node.args else 0
                self.assertGreaterEqual(len(slice_nodes_after), num_inputs,
                                      f"Should have at least {num_inputs} slice nodes")
                # Cat should be removed
                self.assertEqual(len(cat_nodes_after), 0,
                               "Cat node should be removed")

        # Setup wrapper - replace the pass function in cat_optimization module
        from torchair._acl_concrete_graph import cat_optimization
        wrapped_cat_opt = create_cat_optimization_pass_wrapper(assert_multiple_inputs_optimization)
        
        # Save original and replace
        original_cat_opt = cat_optimization.optimize_cat_with_out_tensor
        cat_optimization.optimize_cat_with_out_tensor = wrapped_cat_opt
        
        try:
            config = CompilerConfig()
            config.mode = "reduce-overhead"
            config.debug.run_eagerly = True
            aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

            model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
            x = torch.randn(8, dtype=torch.float32)
            result = model(x)
            
            expected = torch.cat([x.exp(), x.exp(), x.exp()], dim=0)
            self.assertTrue(torch.allclose(result, expected, atol=1e-5))
        finally:
            # Restore original
            cat_optimization.optimize_cat_with_out_tensor = original_cat_opt


if __name__ == '__main__':
    unittest.main()
