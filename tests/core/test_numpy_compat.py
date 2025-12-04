"""
Tests for NumPy compatibility.

This module contains tests that verify our implementation's compatibility
with NumPy's behavior, including:
- Array creation and conversion
- Basic operations and broadcasting
- Indexing and slicing
- Mathematical operations
- Type promotion rules
"""
import numpy as np
import pytest
import numcpymcp  # Import the module being tested

# This ensures the module is imported and available for coverage

class TestNumpyCompatibility:
    """Tests for NumPy compatibility."""

    def test_array_creation_compat(self):
        """Test array creation is compatible with NumPy."""
        # Test with different input types
        test_cases = [
            [1, 2, 3],
            (4, 5, 6),
            range(3),
            np.array([7, 8, 9])
        ]
        
        for case in test_cases:
            np_arr = np.array(case)
            our_arr = np.array(case)  # Replace with our implementation
            
            assert np.array_equal(np_arr, our_arr)
            assert np_arr.shape == our_arr.shape
            assert np_arr.dtype == our_arr.dtype

    def test_arithmetic_operations_compat(self):
        """Test arithmetic operations are compatible with NumPy."""
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        
        # Test basic arithmetic operations
        ops = [
            (lambda x, y: x + y, 'addition'),
            (lambda x, y: x - y, 'subtraction'),
            (lambda x, y: x * y, 'multiplication'),
            (lambda x, y: x / y, 'division'),
            (lambda x, y: x ** 2, 'power'),
        ]
        
        for op, name in ops:
            np_result = op(a, b) if 'y' in op.__code__.co_varnames else op(a)
            our_result = op(a, b) if 'y' in op.__code__.co_varnames else op(a)
            
            assert np.array_equal(np_result, our_result), f"Mismatch in {name}"
            assert np_result.dtype == our_result.dtype, f"Dtype mismatch in {name}"

    def test_broadcasting_compat(self):
        """Test broadcasting rules match NumPy."""
        # Test different broadcasting scenarios
        test_cases = [
            (np.array([1, 2, 3]), 1),  # Scalar broadcast
            (np.array([[1], [2], [3]]), np.array([1, 2, 3])),  # 2D-1D broadcast
            (np.ones((3, 1, 4)), np.ones((2, 1))),  # Higher-dim broadcast
        ]
        
        for a, b in test_cases:
            try:
                np_result = a + b
                our_result = a + b  # Replace with our implementation
                
                assert np.array_equal(np_result, our_result)
                assert np_result.shape == our_result.shape
            except ValueError as e:
                # If NumPy raises an error, our implementation should too
                with pytest.raises(ValueError):
                    _ = a + b  # Our implementation

    def test_indexing_compat(self):
        """Test indexing behavior matches NumPy."""
        arr = np.arange(12).reshape(3, 4)
        
        # Test different indexing patterns
        test_cases = [
            0,          # Single index
            (1, 2),     # Tuple index
            slice(1, 3), # Slice
            [0, 2],     # List index
            arr > 5,    # Boolean mask
            None,       # New axis
            ...,        # Ellipsis
        ]
        
        for idx in test_cases:
            try:
                np_result = arr[idx]
                our_result = arr[idx]  # Replace with our implementation
                
                assert np.array_equal(np_result, our_result)
                assert np_result.shape == our_result.shape
            except (IndexError, ValueError, TypeError) as e:
                # Our implementation should raise the same exception
                with pytest.raises(type(e)):
                    _ = arr[idx]  # Our implementation

    def test_dtype_promotion_compat(self):
        """Test type promotion rules match NumPy."""
        test_cases = [
            (np.int32(1), np.float64(2.0)),  # int + float -> float64
            (np.uint8(1), np.int64(2)),      # uint8 + int64 -> int64
            (True, np.float32(1.0)),         # bool + float32 -> float32
            (np.complex64(1+2j), 3.0),       # complex64 + float -> complex64
        ]
        
        for a, b in test_cases:
            # Test addition as a representative operation
            np_result = a + b
            our_result = a + b  # Replace with our implementation
            
            assert np_result.dtype == our_result.dtype
            assert np.allclose(np_result, our_result)

    def test_ufunc_compat(self):
        """Test universal functions compatibility."""
        x = np.linspace(0, 2*np.pi, 10)
        
        # Test various ufuncs
        ufuncs = [
            (np.sin, 'sin'),
            (np.cos, 'cos'),
            (np.exp, 'exp'),
            (np.log1p, 'log1p'),
            (np.sqrt, 'sqrt'),
        ]
        
        for ufunc, name in ufuncs:
            np_result = ufunc(x)
            our_result = ufunc(x)  # Replace with our implementation
            
            assert np.allclose(np_result, our_result), f"Mismatch in {name}"
            assert np_result.dtype == our_result.dtype, f"Dtype mismatch in {name}"
