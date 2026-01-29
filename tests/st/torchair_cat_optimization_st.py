import sys
import logging
import unittest

import torch
import _privateuse1_backend

import torchair
from torchair.configs.compiler_config import CompilerConfig
from torchair.core.utils import logger

from torchair_st_stub_aclgraph_utils import (
    StubNpu,
    patch_ops_npu_module,
    patch_torch_point_npu_module,
    patch_torch_npu_module,
)
from torchair_st_utils import generate_faked_module, create_cat_optimization_pass_wrapper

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
        from torchair._acl_concrete_graph import cat_optimization
        self.optimize_cat_with_out_tensor = cat_optimization.optimize_cat_with_out_tensor
        return super().setUp()

    def tearDown(self) -> None:
        torch.ops.npu = self.original_npu_module
        torch.npu = self.original_torch_point_npu_module
        sys.modules['torch_npu'] = self.original_torch_npu_module
        from torchair._acl_concrete_graph.fx2acl_converter import AclConcreteGraph
        AclConcreteGraph.__call__ = self.call_bak
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = self.optimize_cat_with_out_tensor
        return super().tearDown()

    def assert_cat_optimization_success(self, graph_before, graph_after):
        """Verify that cat was replaced with empty + slice + out operations."""
        cat_found_after = False
        empty_found_after = False
        slice_found_after = False
        out_ops_found_after = False
        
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

    def assert_optimization_skipped(self, graph_before, graph_after):
        """Verify that optimization was skipped."""
        cat_nodes_before = [n for n in graph_before.graph.nodes 
                            if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
        cat_nodes_after = [n for n in graph_after.graph.nodes 
                            if n.op == "call_function" and n.target == torch.ops.aten.cat.default]
        
        # Cat node should still exist (optimization skipped)
        self.assertEqual(len(cat_nodes_before), len(cat_nodes_after),
                           "Cat node should still exist when optimization is skipped")

    def test_cat_optimization_basic(self):
        """Test basic cat optimization: cat replaced with empty + slice + out operations."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_cat_optimization_success)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        x = torch.randn(8, dtype=torch.float32)
        result = model(x)
        
        expected = torch.cat([x.exp(), x.exp()], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_wrong_order(self):
        """Test basic cat optimization: cat replaced with empty + slice + out operations."""
        def f(x):
            output2 = x.exp()
            output1 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_optimization_skipped)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        x = torch.randn(8, dtype=torch.float32)
        result = model(x)

    def test_cat_optimization_skip_non_first_dim(self):
        """Test that cat optimization is skipped for non-first dimension concatenation."""
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            result = torch.cat([output1, output2], dim=1)
            return result

        x = torch.randn(2, 8, dtype=torch.float32)
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_optimization_skipped)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        result = model(x)

    def test_cat_optimization_skip_no_out_variant(self):
        """Test that cat optimization is skipped when upstream ops don't support .out variant."""
        def f(x):
            # view doesn't support .out variant
            output1 = x.view(-1)
            output2 = x.view(-1)
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_optimization_skipped)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        result = model(x)

    def test_cat_optimization_different_ops(self):
        """Test cat optimization with different upstream operations."""
        def f(x, y):
            output1 = x.exp()
            output2 = x.sin()
            output3 = x.clone()
            output3.add_(y)
            result = torch.cat([output1, output2, output3], dim=0)
            return result
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_cat_optimization_success)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        x = torch.randn(8, 3, dtype=torch.float32)
        y = torch.randn(8, 3, dtype=torch.float32)
        result = model(x, y)

        expected = torch.cat([x.exp(), x.sin(), x + y], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_cross_stream_without_event_skip(self):
        """Test that cat optimization is skipped for cross-stream without event synchronization."""
        def f(x):
            output1 = x.exp()
            with torchair.scope.npu_stream_switch('1'):
                output2 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_optimization_skipped)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        result = model(x)

    def test_cat_optimization_cross_stream_with_event_success(self):
        """Test that cat optimization succeeds for cross-stream with event synchronization."""
        def f(x):
            output1 = x.exp()
            record = torchair.ops.record()
            with torchair.scope.npu_stream_switch('1'):
                torchair.ops.wait([record])
                output2 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_cat_optimization_success)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        result = model(x)
        
        expected = torch.cat([x.exp(), x.exp()], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_cross_stream_multiple_streams_with_event(self):
        """Test cat optimization with multiple streams and event synchronization."""
        def f(x):
            with torchair.scope.npu_stream_switch('1'):
                output1 = x.exp()
                record1 = torchair.ops.record()
            with torchair.scope.npu_stream_switch('2'):
                torchair.ops.wait([record1])
                output2 = x.exp()
            with torchair.scope.npu_stream_switch('3'):
                torchair.ops.wait([output2])
                output3 = x.exp()
            result = torch.cat([output1, output2, output3], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        from torchair._acl_concrete_graph import cat_optimization
        cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_cat_optimization_success)
        
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

        model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
        result = model(x)
        
        expected = torch.cat([x.exp(), x.exp(), x.exp()], dim=0)
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))

    def test_cat_optimization_skip_private_format(self):
        """Test that cat optimization is skipped when input tensors have private format.
        
        Private format tensors (e.g., NC1HWC0, FRACTAL_Z) have different memory layout,
        so slice operation may not work correctly. The optimization should be skipped.
        """
        def f(x):
            output1 = x.exp()
            output2 = x.exp()
            result = torch.cat([output1, output2], dim=0)
            return result

        x = torch.randn(8, dtype=torch.float32)
        
        # Mock get_npu_format to return private format (FORMAT_NC1HWC0 = 3)
        original_get_npu_format = sys.modules['torch_npu'].get_npu_format
        sys.modules['torch_npu'].get_npu_format = lambda tensor: 3  # FORMAT_NC1HWC0
        
        try:
            from torchair._acl_concrete_graph import cat_optimization
            cat_optimization.optimize_cat_with_out_tensor = create_cat_optimization_pass_wrapper(self.assert_optimization_skipped)
            
            config = CompilerConfig()
            config.mode = "reduce-overhead"
            config.debug.run_eagerly = True
            aclgraph_backend = torchair.get_npu_backend(compiler_config=config)

            model = torch.compile(f, backend=aclgraph_backend, dynamic=True)
            result = model(x)
        finally:
            # Restore original get_npu_format
            sys.modules['torch_npu'].get_npu_format = original_get_npu_format


if __name__ == '__main__':
    unittest.main()
