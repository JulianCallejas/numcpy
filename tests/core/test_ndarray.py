"""
Tests for the ndarray class in the NumPy C implementation.

This module contains tests for basic ndarray functionality including:
- Array creation
- Array properties (shape, dtype, strides, etc.)
- Basic operations (copy, view, etc.)
- Array conversion
"""
import numpy as np
import pytest

class TestNdarrayCreation:
    """Tests for ndarray creation and initialization."""
    
    def test_array_creation_from_list(self):
        """Test array creation from Python lists."""
        # 1D array
        arr = np.array([1, 2, 3, 4])
        assert arr.shape == (4,)
        assert arr.dtype == np.int64
        
        # 2D array
        arr = np.array([[1, 2], [3, 4]])
        assert arr.shape == (2, 2)
        
        # Empty array
        arr = np.array([])
        assert arr.shape == (0,)
    
    def test_array_creation_with_dtype(self, dtype_fixture):
        """Test array creation with explicit dtype."""
        arr = np.array([1, 2, 3, 4], dtype=dtype_fixture)
        assert arr.dtype == np.dtype(dtype_fixture)
        
    def test_zeros_creation(self, shape_fixture):
        """Test creation of zero-initialized arrays."""
        arr = np.zeros(shape_fixture)
        assert arr.shape == shape_fixture
        assert np.all(arr == 0)
    
    def test_ones_creation(self, shape_fixture):
        """Test creation of one-initialized arrays."""
        arr = np.ones(shape_fixture)
        assert arr.shape == shape_fixture
        assert np.all(arr == 1)
    
    def test_empty_creation(self, shape_fixture):
        """Test creation of uninitialized arrays."""
        arr = np.empty(shape_fixture)
        assert arr.shape == shape_fixture
        # No assertion about content since it's uninitialized


class TestNdarrayProperties:
    """Tests for ndarray properties."""
    
    def test_shape_property(self):
        """Test the shape property of ndarray."""
        # 1D array
        arr = np.array([1, 2, 3])
        assert arr.shape == (3,)
        
        # 2D array
        arr = np.array([[1, 2], [3, 4]])
        assert arr.shape == (2, 2)
        
        # Reshape and check
        arr.shape = (4,)
        assert arr.shape == (4,)
    
    def test_dtype_property(self, dtype_fixture):
        """Test the dtype property of ndarray."""
        arr = np.array([1, 2, 3], dtype=dtype_fixture)
        assert arr.dtype == np.dtype(dtype_fixture)
    
    def test_strides_property(self):
        """Test the strides property of ndarray."""
        # Contiguous array
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
        if arr.flags.c_contiguous:
            assert arr.strides == (12, 4)  # 3 elements * 4 bytes each, then 4 bytes per element
    
    def test_ndim_property(self):
        """Test the ndim property of ndarray."""
        assert np.array(1).ndim == 0  # Scalar
        assert np.array([1]).ndim == 1  # 1D
        assert np.array([[1]]).ndim == 2  # 2D
    
    def test_size_property(self):
        """Test the size property of ndarray."""
        assert np.array([1, 2, 3]).size == 3
        assert np.array([[1, 2], [3, 4]]).size == 4


class TestNdarrayMethods:
    """Tests for ndarray methods."""
    
    def test_reshape(self):
        """Test the reshape method."""
        arr = np.arange(6)
        reshaped = arr.reshape(2, 3)
        assert reshaped.shape == (2, 3)
        assert np.array_equal(reshaped, np.array([[0, 1, 2], [3, 4, 5]]))
        
        # Test with -1 for inferred dimension
        reshaped = arr.reshape(3, -1)
        assert reshaped.shape == (3, 2)
    
    def test_flatten(self):
        """Test the flatten method."""
        arr = np.array([[1, 2], [3, 4]])
        flat = arr.flatten()
        assert flat.shape == (4,)
        assert np.array_equal(flat, np.array([1, 2, 3, 4]))
    
    def test_copy(self):
        """Test the copy method creates a deep copy."""
        arr = np.array([1, 2, 3])
        arr_copy = arr.copy()
        
        # They should be equal but not the same object
        assert np.array_equal(arr, arr_copy)
        assert arr is not arr_copy
        
        # Modifying the copy shouldn't affect the original
        arr_copy[0] = 99
        assert arr[0] == 1
    
    def test_view(self):
        """Test the view method creates a view, not a copy."""
        arr = np.array([1, 2, 3, 4], dtype=np.int32)
        view = arr.view()
        
        # They should be the same object (same memory)
        assert np.may_share_memory(arr, view)
        
        # Modifying the view affects the original
        view[0] = 99
        assert arr[0] == 99


class TestArrayComparison:
    """Tests for array comparison operations."""
    
    def test_array_equality(self):
        """Test element-wise equality comparison."""
        a = np.array([1, 2, 3])
        b = np.array([1, 2, 4])
        assert np.array_equal(a == b, [True, True, False])
    
    def test_array_comparison_operators(self):
        """Test array comparison operators."""
        a = np.array([1, 2, 3])
        b = np.array([2, 2, 2])
        
        assert np.array_equal(a > b, [False, False, True])
        assert np.array_equal(a < b, [True, False, False])
        assert np.array_equal(a >= b, [False, True, True])
        assert np.array_equal(a <= b, [True, True, False])
        assert np.array_equal(a != b, [True, False, True])


class TestArrayIndexing:
    """Tests for array indexing and slicing."""
    
    def test_basic_indexing(self):
        """Test basic indexing of arrays."""
        arr = np.array([1, 2, 3, 4])
        assert arr[0] == 1
        assert arr[-1] == 4
        
        # 2D array
        arr = np.array([[1, 2], [3, 4]])
        assert arr[0, 0] == 1
        assert arr[1, 1] == 4
    
    def test_slicing(self):
        """Test array slicing."""
        arr = np.array([0, 1, 2, 3, 4])
        assert np.array_equal(arr[1:3], [1, 2])
        assert np.array_equal(arr[::2], [0, 2, 4])
        
        # 2D slicing
        arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        assert np.array_equal(arr[0:2, 1:3], [[2, 3], [5, 6]])
    
    def test_boolean_indexing(self):
        """Test boolean array indexing."""
        arr = np.array([1, 2, 3, 4, 5])
        mask = np.array([True, False, True, False, True])
        assert np.array_equal(arr[mask], [1, 3, 5])
    
    def test_fancy_indexing(self):
        """Test integer array indexing."""
        arr = np.array([10, 20, 30, 40, 50])
        indices = np.array([0, 1, 4])
        assert np.array_equal(arr[indices], [10, 20, 50])


class TestArrayOperations:
    """Tests for array operations."""
    
    def test_arithmetic_operations(self):
        """Test basic arithmetic operations."""
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        
        assert np.array_equal(a + b, [5, 7, 9])
        assert np.array_equal(a - b, [-3, -3, -3])
        assert np.array_equal(a * b, [4, 10, 18])
        assert np.array_equal(b / a, [4.0, 2.5, 2.0])
        assert np.array_equal(b // a, [4, 2, 2])
        assert np.array_equal(b % a, [0, 1, 0])
        assert np.array_equal(a ** 2, [1, 4, 9])
    
    def test_inplace_operations(self):
        """Test in-place operations."""
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        
        a += b
        assert np.array_equal(a, [5, 7, 9])
        
        a *= 2
        assert np.array_equal(a, [10, 14, 18])
    
    def test_universal_functions(self):
        """Test NumPy universal functions."""
        a = np.array([1, 4, 9])
        assert np.array_equal(np.sqrt(a), [1, 2, 3])
        assert np.allclose(np.exp([0, 1]), [1.0, np.exp(1.0)])
        assert np.allclose(np.sin([0, np.pi/2]), [0.0, 1.0], atol=1e-10)
