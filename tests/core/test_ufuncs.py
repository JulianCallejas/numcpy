"""Tests for NumPy universal functions (ufuncs)."""
import unittest
import numpy as np
import math

class TestUfuncs(unittest.TestCase):
    """Test cases for NumPy universal functions."""

    def setUp(self):
        """Set up test fixtures."""
        self.arr1 = np.array([1.0, 2.0, 3.0, 4.0])
        self.arr2 = np.array([0.5, 1.5, 2.5, 3.5])
        self.arr_int = np.array([1, 2, 3, 4])
        self.arr_bool = np.array([True, False, True, False])

    def test_basic_math_ufuncs(self):
        """Test basic mathematical ufuncs."""
        # Addition
        result = np.add(self.arr1, self.arr2)
        expected = np.array([1.5, 3.5, 5.5, 7.5])
        np.testing.assert_array_almost_equal(result, expected)

        # Subtraction
        result = np.subtract(self.arr1, self.arr2)
        expected = np.array([0.5, 0.5, 0.5, 0.5])
        np.testing.assert_array_almost_equal(result, expected)

        # Multiplication
        result = np.multiply(self.arr1, self.arr2)
        expected = np.array([0.5, 3.0, 7.5, 14.0])
        np.testing.assert_array_almost_equal(result, expected)

        # Division
        result = np.divide(self.arr1, self.arr2)
        expected = np.array([2.0, 4/3, 1.2, 8/7])
        np.testing.assert_array_almost_equal(result, expected)

    def test_power_ufuncs(self):
        """Test power and root ufuncs."""
        # Power
        result = np.power(self.arr_int, 2)
        expected = np.array([1, 4, 9, 16])
        np.testing.assert_array_equal(result, expected)

        # Square root
        result = np.sqrt(np.array([1, 4, 9, 16]))
        expected = np.array([1, 2, 3, 4])
        np.testing.assert_array_equal(result, expected)

    def test_trigonometric_ufuncs(self):
        """Test trigonometric ufuncs."""
        angles = np.array([0, np.pi/4, np.pi/2])
        
        # Sine
        result = np.sin(angles)
        expected = np.array([0.0, np.sqrt(2)/2, 1.0])
        np.testing.assert_array_almost_equal(result, expected)
        
        # Cosine
        result = np.cos(angles)
        expected = np.array([1.0, np.sqrt(2)/2, 0.0])
        np.testing.assert_array_almost_equal(result, expected)
        
        # Tangent
        result = np.tan(angles[0:2])  # Avoid division by zero at pi/2
        expected = np.array([0.0, 1.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_exponential_logarithmic_ufuncs(self):
        """Test exponential and logarithmic ufuncs."""
        # Exponential
        result = np.exp(np.array([0, 1, 2]))
        expected = np.array([1.0, math.e, math.e**2])
        np.testing.assert_array_almost_equal(result, expected)
        
        # Natural logarithm
        result = np.log(np.array([1, math.e, math.e**2]))
        expected = np.array([0.0, 1.0, 2.0])
        np.testing.assert_array_almost_equal(result, expected)
        
        # Base-10 logarithm
        result = np.log10(np.array([1, 10, 100]))
        expected = np.array([0.0, 1.0, 2.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_logical_ufuncs(self):
        """Test logical ufuncs."""
        # Logical AND
        result = np.logical_and([True, False, True], [True, True, False])
        expected = np.array([True, False, False])
        np.testing.assert_array_equal(result, expected)
        
        # Logical OR
        result = np.logical_or([True, False, False], [False, False, True])
        expected = np.array([True, False, True])
        np.testing.assert_array_equal(result, expected)
        
        # Logical NOT
        result = np.logical_not([True, False, True])
        expected = np.array([False, True, False])
        np.testing.assert_array_equal(result, expected)

    def test_comparison_ufuncs(self):
        """Test comparison ufuncs."""
        # Equal
        result = np.equal(self.arr1, np.array([1.0, 2.0, 4.0, 4.0]))
        expected = np.array([True, True, False, True])
        np.testing.assert_array_equal(result, expected)
        
        # Greater than
        result = np.greater(self.arr1, 2.0)
        expected = np.array([False, False, True, True])
        np.testing.assert_array_equal(result, expected)
        
        # Less than or equal
        result = np.less_equal(self.arr1, 2.0)
        expected = np.array([True, True, False, False])
        np.testing.assert_array_equal(result, expected)

    def test_ufunc_attributes(self):
        """Test ufunc attributes and methods."""
        # Test reduce
        result = np.add.reduce(self.arr_int)
        self.assertEqual(result, 10)  # 1+2+3+4 = 10
        
        # Test accumulate
        result = np.add.accumulate(self.arr_int)
        expected = np.array([1, 3, 6, 10])
        np.testing.assert_array_equal(result, expected)
        
        # Test outer
        result = np.multiply.outer(self.arr_int, [1, 10, 100])
        expected = np.array([
            [1, 10, 100],
            [2, 20, 200],
            [3, 30, 300],
            [4, 40, 400]
        ])
        np.testing.assert_array_equal(result, expected)

    def test_ufunc_dtypes(self):
        """Test ufunc behavior with different dtypes."""
        # Integer division
        result = np.floor_divide(np.array([5, 3, 7], dtype=np.int32), 2)
        expected = np.array([2, 1, 3], dtype=np.int32)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.int32)
        
        # Float division
        result = np.true_divide(np.array([5, 3, 7], dtype=np.int32), 2)
        expected = np.array([2.5, 1.5, 3.5])
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.float64)

    def test_ufunc_where_parameter(self):
        """Test the where parameter in ufuncs."""
        arr = np.array([1, 2, 3, 4])
        out = np.zeros(4, dtype=int)
        mask = np.array([True, False, True, False])
        
        # Only add 1 where mask is True
        np.add(arr, 1, out=out, where=mask)
        expected = np.array([2, 0, 4, 0])
        np.testing.assert_array_equal(out, expected)

if __name__ == '__main__':
    unittest.main()
