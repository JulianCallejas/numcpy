"""Tests for error conditions and exceptions in the NumPy C implementation.

This module contains tests that verify proper error handling for:
- Invalid array operations
- Type mismatches
- Out-of-bounds access
- Invalid shapes and dimensions
- Memory allocation failures
- Other error conditions
"""
import unittest
import numpy as np
import pytest
from numpy.testing import assert_raises, assert_raises_regex

class TestErrorHandling(unittest.TestCase):
    """Test cases for error conditions and exceptions."""

    def test_invalid_operations(self):
        """Test invalid array operations raise appropriate exceptions."""
        # Test adding arrays of different shapes
        a = np.array([1, 2, 3])
        b = np.array([1, 2])
        with assert_raises(ValueError):
            a + b

        # Test invalid type promotion
        with assert_raises(TypeError):
            a + 'invalid'

    def test_out_of_bounds_access(self):
        """Test that out-of-bounds access raises IndexError."""
        a = np.array([1, 2, 3])
        
        # Test single index out of bounds
        with assert_raises(IndexError):
            _ = a[5]
            
        # Test negative index out of bounds
        with assert_raises(IndexError):
            _ = a[-4]
            
        # Test multi-dimensional out of bounds
        b = np.array([[1, 2], [3, 4]])
        with assert_raises(IndexError):
            _ = b[2, 1]

    def test_invalid_shapes(self):
        """Test operations with invalid shapes."""
        # Test invalid reshape
        a = np.arange(6)
        with assert_raises(ValueError):
            a.reshape((3, 3))  # Cannot reshape 6 elements into 3x3
            
        # Test invalid broadcast
        a = np.ones((3, 3))
        b = np.ones((2, 2))
        with assert_raises(ValueError):
            a + b

    def test_type_errors(self):
        """Test type-related errors."""
        # Test invalid dtype
        with assert_raises(TypeError):
            np.array([1, 2, 3], dtype='invalid_type')
            
        # Test invalid type for operation
        a = np.array([1, 2, 3])
        with assert_raises(TypeError):
            a + 'string'

    def test_memory_errors(self):
        """Test memory-related errors (where applicable)."""
        # Test creating an array with invalid size
        with assert_raises(ValueError):
            np.empty((2**64,), dtype=np.uint8)  # Unrealistically large array

    def test_ufunc_errors(self):
        """Test error handling in universal functions."""
        # Test divide by zero
        a = np.array([1, 2, 0])
        b = np.array([1, 0, 1])
        with np.errstate(divide='raise', invalid='raise'):
            with assert_raises(FloatingPointError):
                a / b

    def test_custom_error_messages(self):
        """Test that error messages are clear and helpful."""
        a = np.array([1, 2, 3])
        b = np.array([1, 2])
        
        # Test error message for shape mismatch
        with assert_raises_regex(ValueError, 'operands could not be broadcast'):
            a + b
            
        # Test error message for invalid index
        with assert_raises_regex(IndexError, 'out of bounds'):
            _ = a[10]

    @pytest.mark.xfail(raises=NotImplementedError, strict=True)
    def test_unimplemented_features(self):
        """Test that unimplemented features raise NotImplementedError."""
        # This is a template for testing unimplemented features
        # Replace with actual tests when implementing new features
        raise NotImplementedError("This feature is not yet implemented")

    def test_validation_functions(self):
        """Test input validation helper functions."""
           
        # Test shape validation with negative dimensions
        with assert_raises(ValueError):
            np.ones((1, -1))  # Negative dimensions not allowed
            
        # Test invalid dtype
        with assert_raises(TypeError):
            np.array([1, 2, 3], dtype='invalid_dtype')
            
        # Test invalid shape (non-integer dimensions)
        with assert_raises(TypeError):
            np.ones((1.5, 2))  # Shape must contain integers

    def test_error_context(self):
        """Test that error context is preserved in exceptions."""
        try:
            a = np.array([1, 2, 3])
            b = np.array([1, 2])
            a + b
        except ValueError as e:
            assert 'operands could not be broadcast' in str(e)
            assert 'with shapes (3,) (2,)' in str(e)
        else:
            self.fail("Expected ValueError not raised")

if __name__ == '__main__':
    unittest.main()
