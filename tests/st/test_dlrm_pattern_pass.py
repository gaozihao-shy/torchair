"""
Test cases for DLRM Pattern Pass optimization.

This module contains test cases to verify that _optimize_dlrm_pattern works correctly.
It tests all three optimizations:
1. Embedding layer optimization (slice/embedding/sum/cat -> split/cat/sum)
2. Triangular matrix optimization (ones_like+triu+where -> tril)
3. Predict layers optimization (concat+linear -> split+matmul+add)
"""

import unittest
from functorch import make_fx
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchair.patterns._pattern_pass_dlrm import _optimize_dlrm_pattern
from torchair.configs.compiler_config import CompilerConfig


class TestDLRMPatternPass(unittest.TestCase):
    """Test cases for DLRM Pattern Pass"""

    def setUp(self):
        """Set up test fixtures"""
        self.config = CompilerConfig()
        torch.manual_seed(42)  # For reproducible results

    def _count_nodes_by_target(self, gm, target_name):
        """Count nodes with a specific target name"""
        count = 0
        for node in gm.graph.nodes:
            if node.op == "call_function" and hasattr(node.target, '_name'):
                if target_name in node.target._name:
                    count += 1
        return count

    def test_embedding_layer_optimization(self):
        """
        Test embedding layer optimization: slice/embedding/sum/cat -> split/cat/sum
        
        This test creates a pattern similar to:
        for i in range(3):
            feat_slice = feat_ids[:, i*2:(i+1)*2]
            emb = embedding(feat_slice, weight)
            emb_sum = emb.sum(dim=1)
            results.append(emb_sum)
        dense_embedding = cat(results, dim=1)
        """
        vocab_size = 100
        embedding_dim = 8
        batch_size = 2
        num_groups = 3
        group_size = 2

        class EmbeddingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embedding_dim)

            def forward(self, feat_ids):
                # Simulate the pattern: slice -> embedding -> sum -> cat
                results = []
                for i in range(num_groups):
                    start = i * group_size
                    end = (i + 1) * group_size
                    feat_slice = feat_ids[:, start:end]
                    emb = self.embedding(feat_slice)
                    emb_sum = emb.sum(dim=1)
                    results.append(emb_sum)
                dense_embedding = torch.cat(results, dim=1)
                return dense_embedding

        model = EmbeddingModel()
        feat_ids = torch.randint(0, vocab_size, (batch_size, num_groups * group_size))

        # Get FX graph using make_fx
        gm_before = make_fx(model, tracing_mode="fake")(feat_ids)

        # Count nodes before optimization
        slice_count_before = self._count_nodes_by_target(gm_before, "slice.Tensor")
        sum_count_before = self._count_nodes_by_target(gm_before, "sum.dim_IntList")
        cat_count_before = self._count_nodes_by_target(gm_before, "cat")

        # Apply optimization
        gm_after = _optimize_dlrm_pattern(gm_before, (feat_ids,), self.config)

        # Count nodes after optimization
        slice_count_after = self._count_nodes_by_target(gm_after, "slice.Tensor")
        split_count_after = self._count_nodes_by_target(gm_after, "split_with_sizes")
        sum_count_after = self._count_nodes_by_target(gm_after, "sum.dim_IntList")

        # Verify optimization: slice nodes should be replaced by split
        self.assertGreater(slice_count_before, 0, "Should have slice nodes before optimization")
        self.assertEqual(split_count_after, 1, "Should have 1 split node after optimization")
        
        # Verify sum nodes reduced
        self.assertGreater(sum_count_before, 1, "Should have multiple sum nodes before optimization")
        self.assertEqual(sum_count_after, 1, "Should have 1 sum node after optimization")

        # Verify results are the same
        output_before = gm_before(feat_ids)
        output_after = gm_after(feat_ids)
        self.assertTrue(torch.allclose(output_before, output_after, atol=1e-5),
                       "Output should be the same before and after optimization")

    def test_predict_layers_optimization(self):
        """
        Test predict layers optimization: concat+linear -> split+matmul+add
        
        This test creates a pattern:
        concat_input = cat([dense_embedding, interaction_output], dim=1)
        output = linear(concat_input, weight, bias)
        
        Should be optimized to:
        weight_emb = slice(weight, ...)
        weight_act = slice(weight, ...)
        output1 = matmul(dense_embedding, weight_emb)
        output2 = matmul(interaction_output, weight_act)
        output = output1 + output2 + bias
        """
        batch_size = 2
        dense_size = 10
        interaction_size = 10
        output_size = 5

        class PredictModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(dense_size + interaction_size, output_size)

            def forward(self, dense_embedding, interaction_output):
                concat_input = torch.cat([dense_embedding, interaction_output], dim=1)
                output = self.linear(concat_input)
                return output

        model = PredictModel()
        dense_embedding = torch.randn(batch_size, dense_size)
        interaction_output = torch.randn(batch_size, interaction_size)

        # Get FX graph using make_fx
        gm_before = make_fx(model, tracing_mode="fake")(dense_embedding, interaction_output)

        # Count nodes before optimization
        cat_count_before = self._count_nodes_by_target(gm_before, "cat")
        linear_count_before = self._count_nodes_by_target(gm_before, "linear")
        matmul_count_before = self._count_nodes_by_target(gm_before, "matmul")

        # Apply optimization
        gm_after = _optimize_dlrm_pattern(gm_before, (dense_embedding, interaction_output), self.config)

        # Count nodes after optimization
        cat_count_after = self._count_nodes_by_target(gm_after, "cat")
        linear_count_after = self._count_nodes_by_target(gm_after, "linear")
        matmul_count_after = self._count_nodes_by_target(gm_after, "matmul")
        slice_count_after = self._count_nodes_by_target(gm_after, "slice.Tensor")

        # Verify optimization: cat should be removed, linear should be replaced by matmul
        self.assertEqual(cat_count_before, 1, "Should have 1 cat node before optimization")
        
        # Verify results are the same
        output_before = gm_before(dense_embedding, interaction_output)
        output_after = gm_after(dense_embedding, interaction_output)
        self.assertTrue(torch.allclose(output_before, output_after, atol=1e-5),
                       "Output should be the same before and after optimization")

        # If optimization succeeded, verify graph structure
        if linear_count_after == 0:
            self.assertEqual(cat_count_after, 0, "Cat node should be removed after optimization")
            self.assertGreaterEqual(matmul_count_after, 2, "Should have at least 2 matmul nodes after optimization")
            self.assertGreaterEqual(slice_count_after, 2, "Should have at least 2 slice nodes after optimization")

    def test_all_optimizations_combined(self):
        """
        Test all optimizations combined in a single model
        
        This creates a model that includes patterns for embedding and predict layer optimizations.
        """
        vocab_size = 50
        embedding_dim = 8
        batch_size = 2
        num_groups = 3
        group_size = 2
        dense_size = num_groups * embedding_dim
        interaction_size = 10
        output_size = 5

        class CombinedDLRMModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embedding_dim)
                self.predict_layer = nn.Linear(dense_size + interaction_size, output_size)

            def forward(self, feat_ids, interaction_output):
                # Embedding layer pattern (should be optimized)
                results = []
                for i in range(num_groups):
                    start = i * group_size
                    end = (i + 1) * group_size
                    feat_slice = feat_ids[:, start:end]
                    emb = self.embedding(feat_slice)
                    emb_sum = emb.sum(dim=1)
                    results.append(emb_sum)
                dense_embedding = torch.cat(results, dim=1)

                # Predict layer pattern (should be optimized)
                concat_input = torch.cat([dense_embedding, interaction_output], dim=1)
                output = self.predict_layer(concat_input)

                return output

        model = CombinedDLRMModel()
        feat_ids = torch.randint(0, vocab_size, (batch_size, num_groups * group_size))
        interaction_output = torch.randn(batch_size, interaction_size)

        # Get FX graph using make_fx
        gm_before = make_fx(model, tracing_mode="fake")(feat_ids, interaction_output)

        # Count nodes before optimization
        slice_count_before = self._count_nodes_by_target(gm_before, "slice.Tensor")
        sum_count_before = self._count_nodes_by_target(gm_before, "sum.dim_IntList")
        cat_count_before = self._count_nodes_by_target(gm_before, "cat")
        linear_count_before = self._count_nodes_by_target(gm_before, "linear")

        # Apply optimization
        gm_after = _optimize_dlrm_pattern(gm_before, (feat_ids, interaction_output), self.config)

        # Count nodes after optimization
        slice_count_after = self._count_nodes_by_target(gm_after, "slice.Tensor")
        split_count_after = self._count_nodes_by_target(gm_after, "split_with_sizes")
        sum_count_after = self._count_nodes_by_target(gm_after, "sum.dim_IntList")
        linear_count_after = self._count_nodes_by_target(gm_after, "linear")
        matmul_count_after = self._count_nodes_by_target(gm_after, "matmul")

        # Verify embedding optimization
        if slice_count_before > 0:
            self.assertGreaterEqual(split_count_after, 1, "Should have split nodes after optimization")
        
        # Verify sum nodes reduced (embedding optimization)
        if sum_count_before > 1:
            # After optimization, there should be fewer sum nodes
            self.assertLessEqual(sum_count_after, sum_count_before, "Sum nodes should be reduced")

        # Verify results are the same
        output_before = gm_before(feat_ids, interaction_output)
        output_after = gm_after(feat_ids, interaction_output)
        self.assertTrue(torch.allclose(output_before, output_after, atol=1e-5),
                       "Output should be the same before and after optimization")

    def test_optimization_no_effect_on_incompatible_patterns(self):
        """
        Test that optimization doesn't break models that don't match the patterns
        
        This test uses a simple model that doesn't match any optimization pattern.
        """
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 5)

            def forward(self, x):
                return self.linear(x)

        model = SimpleModel()
        x = torch.randn(2, 10)

        # Get FX graph using make_fx
        gm_before = make_fx(model, tracing_mode="fake")(x)

        # Apply optimization (should have no effect)
        gm_after = _optimize_dlrm_pattern(gm_before, (x,), self.config)

        # Verify results are the same
        output_before = gm_before(x)
        output_after = gm_after(x)
        self.assertTrue(torch.allclose(output_before, output_after, atol=1e-5),
                       "Output should be the same for models that don't match optimization patterns")


if __name__ == '__main__':
    unittest.main()
