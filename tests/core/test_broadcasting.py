"""Tests for NumPy array broadcasting rules."""
import unittest
import numpy as np

class TestBroadcasting(unittest.TestCase):
    """Test cases for NumPy array broadcasting rules."""

    def test_scalar_broadcasting(self):
        """Test broadcasting with scalar values."""
        arr = np.array([[1, 2, 3], [4, 5, 6]])
        
        # Scalar addition
        result = arr + 1
        expected = np.array([[2, 3, 4], [5, 6, 7]])
        np.testing.assert_array_equal(result, expected)
        
        # Scalar multiplication
        result = arr * 2
        expected = np.array([[2, 4, 6], [8, 10, 12]])
        np.testing.assert_array_equal(result, expected)

    def test_1d_array_broadcasting(self):
        """Test broadcasting with 1D arrays."""
        # 2D array with shape (3, 4)
        arr = np.array([[0, 0, 0, 0],
                       [1, 1, 1, 1],
                       [2, 2, 2, 2]])
        
        # 1D array with shape (4,)
        vec = np.array([1, 2, 3, 4])
        
        # Broadcasting vec to match arr's last dimension
        result = arr + vec
        expected = np.array([[1, 2, 3, 4],
                            [2, 3, 4, 5],
                            [3, 4, 5, 6]])
        np.testing.assert_array_equal(result, expected)
        
        # Broadcasting with different axis
        vec_col = np.array([[1], [2], [3]])  # shape (3, 1)
        result = arr + vec_col
        expected = np.array([[1, 1, 1, 1],
                            [3, 3, 3, 3],
                            [5, 5, 5, 5]])
        np.testing.assert_array_equal(result, expected)

    def test_2d_array_broadcasting(self):
        """Test broadcasting with 2D arrays."""
        # 3D array with shape (2, 3, 4)
        arr = np.array([[[ 0,  1,  2,  3],
                         [ 4,  5,  6,  7],
                         [ 8,  9, 10, 11]],
                        
                        [[12, 13, 14, 15],
                         [16, 17, 18, 19],
                         [20, 21, 22, 23]]])
        
        # 2D array with shape (3, 1)
        vec = np.array([[1], [2], [3]])
        
        # Broadcasting vec to match arr's last two dimensions
        result = arr + vec
        expected = np.array([[[ 1,  2,  3,  4],
                              [ 6,  7,  8,  9],
                              [11, 12, 13, 14]],
                             
                             [[13, 14, 15, 16],
                              [18, 19, 20, 21],
                              [23, 24, 25, 26]]])
        np.testing.assert_array_equal(result, expected)

    def test_broadcasting_rules(self):
        """Test NumPy's broadcasting rules."""
        # Shapes that can be broadcast together
        shapes = [
            ((5, 4), (1,)),      # (5,4) + (1,) -> (5,4)
            ((5, 4), (4,)),      # (5,4) + (4,) -> (5,4)
            ((15, 3, 5), (15, 1, 5)),  # (15,3,5) + (15,1,5) -> (15,3,5)
            ((15, 3, 5), (15, 3, 1)),  # (15,3,5) + (15,3,1) -> (15,3,5)
            ((15, 1, 5, 1), (3, 1, 1))  # (15,1,5,1) + (3,1,1) -> (15,3,5,1)
        ]
        
        for shape1, shape2 in shapes:
            arr1 = np.ones(shape1)
            arr2 = np.ones(shape2)
            result = arr1 + arr2  # Should not raise ValueError
            self.assertEqual(result.shape, np.broadcast_shapes(shape1, shape2))

    def test_broadcasting_errors(self):
        """Test that invalid broadcasting raises errors."""
        # Shapes that cannot be broadcast together
        invalid_shapes = [
            ((3,), (4,)),         # Incompatible shapes
            ((2, 3), (2,)),       # Not compatible for broadcasting
            ((5, 4), (5, 4, 3)),  # Incompatible dimensions
            ((3, 4), (3, 3))      # Non-broadcastable dimensions
        ]
        
        for shape1, shape2 in invalid_shapes:
            with self.assertRaises(ValueError):
                arr1 = np.ones(shape1)
                arr2 = np.ones(shape2)
                _ = arr1 + arr2  # Should raise ValueError

    def test_broadcast_to(self):
        """Test np.broadcast_to function."""
        arr = np.array([1, 2, 3])
        
        # Broadcast to shape (3, 3)
        result = np.broadcast_to(arr, (3, 3))
        expected = np.array([[1, 2, 3],
                            [1, 2, 3],
                            [1, 2, 3]])
        np.testing.assert_array_equal(result, expected)
        
        # Broadcast with new axis
        result = np.broadcast_to(arr[:, np.newaxis], (3, 4))
        expected = np.array([[1, 1, 1, 1],
                            [2, 2, 2, 2],
                            [3, 3, 3, 3]])
        np.testing.assert_array_equal(result, expected)

    def test_broadcast_arrays(self):
        """Test np.broadcast_arrays function."""
        arr1 = np.array([[1], [2], [3]])
        arr2 = np.array([4, 5, 6])
        
        # Broadcast both arrays to compatible shapes
        result1, result2 = np.broadcast_arrays(arr1, arr2)
        
        expected1 = np.array([[1, 1, 1],
                             [2, 2, 2],
                             [3, 3, 3]])
        expected2 = np.array([[4, 5, 6],
                             [4, 5, 6],
                             [4, 5, 6]])
        
        np.testing.assert_array_equal(result1, expected1)
        np.testing.assert_array_equal(result2, expected2)

    def test_broadcast_shapes(self):
        """Test np.broadcast_shapes function."""
        # Test with simple shapes
        shape = np.broadcast_shapes((3, 1), (1, 4))
        self.assertEqual(shape, (3, 4))
        
        # Test with multiple shapes - using compatible dimensions
        shape = np.broadcast_shapes((1, 5), (3, 1), (2, 1, 1))
        self.assertEqual(shape, (2, 3, 5))
        
        # Test with empty shape (scalar) - using compatible dimensions
        shape = np.broadcast_shapes((), (1, 3), (2, 1))
        self.assertEqual(shape, (2, 3))

    def test_outer_product_via_broadcasting(self):
        """Test outer product implementation using broadcasting."""
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6, 7])
        
        # Outer product using broadcasting
        result = a[:, np.newaxis] * b
        
        expected = np.array([[ 4,  5,  6,  7],
                            [ 8, 10, 12, 14],
                            [12, 15, 18, 21]])
        
        np.testing.assert_array_equal(result, expected)

    def test_broadcasting_with_arithmetic_operations(self):
        """Test broadcasting with various arithmetic operations."""
        a = np.array([[1, 2, 3], [4, 5, 6]])
        b = np.array([10, 20, 30])
        
        # Addition
        result_add = a + b
        expected_add = np.array([[11, 22, 33], [14, 25, 36]])
        np.testing.assert_array_equal(result_add, expected_add)
        
        # Multiplication
        result_mul = a * b
        expected_mul = np.array([[10, 40, 90], [40, 100, 180]])
        np.testing.assert_array_equal(result_mul, expected_mul)
        
        # Power
        result_pow = a ** 2
        expected_pow = np.array([[1, 4, 9], [16, 25, 36]])
        np.testing.assert_array_equal(result_pow, expected_pow)
        
        # Modulo
        result_mod = a % 2
        expected_mod = np.array([[1, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(result_mod, expected_mod)

if __name__ == '__main__':
    unittest.main()
