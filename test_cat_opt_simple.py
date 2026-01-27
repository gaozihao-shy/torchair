"""
Simple test for cat optimization to verify execution order and correctness.
"""

import torch
import torch.fx
from torchair._acl_concrete_graph.cat_optimization import optimize_cat_with_out_tensor


def test_simple_cat():
    """Test basic cat optimization"""
    print("=" * 60)
    print("Test 1: Simple cat optimization")
    print("=" * 60)
    
    class SimpleModel(torch.nn.Module):
        def forward(self, x):
            out1 = x.exp()
            out2 = x.sin()
            result = torch.cat([out1, out2], dim=0)
            return result
    
    model = SimpleModel()
    x = torch.randn(4, dtype=torch.float32)
    
    # Get expected result
    expected = model(x)
    print(f"Expected output shape: {expected.shape}")
    print(f"Expected output: {expected}")
    
    # Trace the model
    traced = torch.fx.symbolic_trace(model)
    print("\nOriginal graph:")
    print(traced.graph)
    
    # Apply optimization
    try:
        optimized = optimize_cat_with_out_tensor(traced)
        print("\nOptimized graph:")
        print(optimized.graph)
        
        # Test execution
        result = optimized(x)
        print(f"\nOptimized output shape: {result.shape}")
        print(f"Optimized output: {result}")
        
        # Verify correctness
        if torch.allclose(expected, result, atol=1e-5):
            print("\n✓ Test PASSED: Results match!")
            return True
        else:
            print("\n✗ Test FAILED: Results don't match!")
            print(f"Max diff: {(expected - result).abs().max()}")
            return False
    except Exception as e:
        print(f"\n✗ Test FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_execution_order():
    """Test that execution order is preserved"""
    print("\n" + "=" * 60)
    print("Test 2: Execution order preservation")
    print("=" * 60)
    
    class OrderTestModel(torch.nn.Module):
        def forward(self, x):
            # These operations must execute in order
            out1 = x + 1.0
            out2 = x + 2.0
            out3 = x + 3.0
            result = torch.cat([out1, out2, out3], dim=0)
            return result
    
    model = OrderTestModel()
    x = torch.randn(3, dtype=torch.float32)
    
    expected = model(x)
    
    traced = torch.fx.symbolic_trace(model)
    print("Original graph:")
    print(traced.graph)
    
    try:
        optimized = optimize_cat_with_out_tensor(traced)
        print("\nOptimized graph:")
        print(optimized.graph)
        
        result = optimized(x)
        
        if torch.allclose(expected, result, atol=1e-5):
            print("\n✓ Test PASSED: Execution order preserved!")
            return True
        else:
            print("\n✗ Test FAILED: Execution order issue!")
            print(f"Expected: {expected}")
            print(f"Got: {result}")
            return False
    except Exception as e:
        print(f"\n✗ Test FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_2d_tensor():
    """Test with 2D tensors"""
    print("\n" + "=" * 60)
    print("Test 3: 2D tensor concatenation")
    print("=" * 60)
    
    class TwoDModel(torch.nn.Module):
        def forward(self, x):
            out1 = x.exp()
            out2 = x.sin()
            result = torch.cat([out1, out2], dim=0)
            return result
    
    model = TwoDModel()
    x = torch.randn(3, 4, dtype=torch.float32)
    
    expected = model(x)
    
    traced = torch.fx.symbolic_trace(model)
    
    try:
        optimized = optimize_cat_with_out_tensor(traced)
        result = optimized(x)
        
        if torch.allclose(expected, result, atol=1e-5):
            print("✓ Test PASSED: 2D tensor works!")
            return True
        else:
            print("✗ Test FAILED: 2D tensor issue!")
            return False
    except Exception as e:
        print(f"✗ Test FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    results = []
    
    results.append(test_simple_cat())
    results.append(test_execution_order())
    results.append(test_2d_tensor())
    
    print("\n" + "=" * 60)
    print(f"Overall: {sum(results)}/{len(results)} tests passed")
    print("=" * 60)
    
    if all(results):
        print("✓ All tests PASSED!")
    else:
        print("✗ Some tests FAILED!")

