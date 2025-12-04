"""Tests for vectorized operations in the NumPy C implementation.

This module contains tests for vectorized operations including:
- Element-wise arithmetic operations
- Comparison operations
- Mathematical functions
- Broadcasting behavior
- Reduction operations
"""
import unittest
import numpy as np
import math
from numpy.testing import assert_array_almost_equal

class TestVectorizedOperations(unittest.TestCase):
    """Test cases for vectorized operations."""

    def setUp(self):
        """Set up test fixtures."""
        self.arr1 = np.array([1.0, 2.0, 3.0, 4.0])
        self.arr2 = np.array([0.5, 1.5, 2.5, 3.5])
        self.matrix1 = np.array([[1, 2], [3, 4]])
        self.matrix2 = np.array([[5, 6], [7, 8]])

    def test_elementwise_arithmetic(self):
        """Test basic element-wise arithmetic operations."""
        # Addition
        result = self.arr1 + self.arr2
        expected = np.array([1.5, 3.5, 5.5, 7.5])
        assert_array_almost_equal(result, expected)

        # Subtraction
        result = self.arr1 - self.arr2
        expected = np.array([0.5, 0.5, 0.5, 0.5])
        assert_array_almost_equal(result, expected)

        # Multiplication
        result = self.arr1 * self.arr2
        expected = np.array([0.5, 3.0, 7.5, 14.0])
        assert_array_almost_equal(result, expected)

        # Division
        result = self.arr1 / self.arr2
        expected = np.array([2.0, 4/3, 1.2, 8/7])
        assert_array_almost_equal(result, expected, decimal=6)

    def test_broadcasting(self):
        """Test broadcasting rules."""
        # Scalar broadcasting
        result = self.arr1 + 10
        expected = np.array([11.0, 12.0, 13.0, 14.0])
        assert_array_almost_equal(result, expected)

        # Array broadcasting
        arr = np.array([1, 2, 3])
        col = np.array([[1], [2], [3]])
        result = arr + col
        expected = np.array([[2, 3, 4],
                           [3, 4, 5],
                           [4, 5, 6]])
        assert_array_almost_equal(result, expected)

    def test_comparison_operations(self):
        """Test vectorized comparison operations."""
        # Greater than
        result = self.arr1 > 2
        expected = np.array([False, False, True, True])
        np.testing.assert_array_equal(result, expected)

        # Equal to
        result = self.arr1 == np.array([1.0, 2.0, 3.0, 5.0])
        expected = np.array([True, True, True, False])
        np.testing.assert_array_equal(result, expected)

    def test_mathematical_functions(self):
        """Test vectorized mathematical functions."""
        # Square root
        result = np.sqrt(self.arr1)
        expected = np.array([1.0, math.sqrt(2), math.sqrt(3), 2.0])
        assert_array_almost_equal(result, expected)

        # Exponential
        result = np.exp(np.array([0, 1, 2]))
        expected = np.array([1.0, math.e, math.e**2])
        assert_array_almost_equal(result, expected)

    def test_reduction_operations(self):
        """Test reduction operations along axes."""
        # Sum
        result = np.sum(self.matrix1)
        self.assertEqual(result, 10)

        # Sum along axis 0 (columns)
        result = np.sum(self.matrix1, axis=0)
        expected = np.array([4, 6])
        assert_array_almost_equal(result, expected)

        # Sum along axis 1 (rows)
        result = np.sum(self.matrix1, axis=1)
        expected = np.array([3, 7])
        assert_array_almost_equal(result, expected)

    def test_boolean_indexing(self):
        """Test boolean array indexing."""
        arr = np.array([1, 2, 3, 4, 5])
        mask = np.array([True, False, True, False, True])
        result = arr[mask]
        expected = np.array([1, 3, 5])
        np.testing.assert_array_equal(result, expected)

    def test_where_operation(self):
        """Test the where operation."""
        result = np.where(self.arr1 > 2, self.arr1, 0)
        expected = np.array([0, 0, 3, 4])
        np.testing.assert_array_equal(result, expected)

    def test_vectorized_string_operations(self):
        """Test vectorized string operations."""
        arr = np.array(['hello', 'world', 'numpy'])
        result = np.char.upper(arr)
        expected = np.array(['HELLO', 'WORLD', 'NUMPY'])
        np.testing.assert_array_equal(result, expected)

    def test_custom_vectorized_function(self):
        """Test creating and using a custom vectorized function."""
        def my_func(x, y):
            return x**2 + y**2
            
        vec_func = np.vectorize(my_func)
        result = vec_func(np.array([1, 2, 3]), np.array([4, 5, 6]))
        expected = np.array([17, 29, 45])
        assert_array_almost_equal(result, expected)

if __name__ == '__main__':
    unittest.main()
