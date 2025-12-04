"""
Tests for array indexing and slicing operations.

This module contains tests for:
- Basic indexing (integer, slice)
- Boolean indexing
- Fancy indexing
- Multi-dimensional indexing
- Ellipsis and newaxis
- Advanced indexing with integer arrays
"""
import numpy as np
import pytest

class TestBasicIndexing:
    """Tests for basic array indexing operations."""
    
    def test_integer_indexing_1d(self):
        """Test basic integer indexing on 1D arrays."""
        arr = np.array([10, 20, 30, 40, 50])
        assert arr[0] == 10
        assert arr[-1] == 50
        assert arr[2] == 30
        
        # Out of bounds should raise IndexError
        with pytest.raises(IndexError):
            _ = arr[5]
    
    def test_slicing_1d(self):
        """Test basic slicing operations on 1D arrays."""
        arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        
        # Basic slices
        assert np.array_equal(arr[2:5], np.array([2, 3, 4]))
        assert np.array_equal(arr[::2], np.array([0, 2, 4, 6, 8]))
        assert np.array_equal(arr[1::2], np.array([1, 3, 5, 7, 9]))
        assert np.array_equal(arr[::-1], np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0]))
        
        # Partial slices
        assert np.array_equal(arr[5:], np.array([5, 6, 7, 8, 9]))
        assert np.array_equal(arr[:5], np.array([0, 1, 2, 3, 4]))


class TestMultiDimensionalIndexing:
    """Tests for multi-dimensional array indexing."""
    
    def test_2d_indexing(self):
        """Test indexing and slicing on 2D arrays."""
        arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        
        # Single element access
        assert arr[0, 0] == 1
        assert arr[1, 2] == 6
        
        # Row access
        assert np.array_equal(arr[1], np.array([4, 5, 6]))
        
        # Column access
        assert np.array_equal(arr[:, 1], np.array([2, 5, 8]))
        
        # Subarray access
        assert np.array_equal(arr[:2, 1:], np.array([[2, 3], [5, 6]]))
    
    def test_3d_indexing(self):
        """Test indexing and slicing on 3D arrays."""
        arr = np.arange(24).reshape(2, 3, 4)
        
        # Single element
        assert arr[1, 2, 3] == 23
        
        # 2D slice
        assert arr[0, 1].shape == (4,)
        
        # Slices in multiple dimensions
        sub = arr[0, 1:, 1:3]
        assert sub.shape == (2, 2)
        assert np.array_equal(sub, np.array([[5, 6], [9, 10]]))


class TestAdvancedIndexing:
    """Tests for advanced indexing operations."""
    
    def test_boolean_indexing(self):
        """Test boolean array indexing."""
        arr = np.array([1, 2, 3, 4, 5])
        mask = np.array([True, False, True, False, True])
        
        # Boolean indexing
        assert np.array_equal(arr[mask], np.array([1, 3, 5]))
        
        # Boolean condition
        assert np.array_equal(arr[arr > 3], np.array([4, 5]))
    
    def test_integer_array_indexing(self):
        """Test integer array indexing."""
        arr = np.array([10, 20, 30, 40, 50])
        
        # Single dimension integer array indexing
        indices = np.array([0, 2, 4])
        assert np.array_equal(arr[indices], np.array([10, 30, 50]))
        
        # Multi-dimensional integer array indexing
        arr2d = np.array([[1, 2], [3, 4], [5, 6]])
        rows = np.array([0, 1, 2])
        cols = np.array([0, 1, 0])
        assert np.array_equal(arr2d[rows, cols], np.array([1, 4, 5]))
    
    def test_mixed_indexing(self):
        """Test mixed advanced and basic indexing."""
        arr = np.arange(12).reshape(3, 4)
        
        # Integer array with slice
        assert np.array_equal(arr[[0, 2], 1:3], np.array([[1, 2], [9, 10]]))
        
        # Boolean with slice
        mask = np.array([True, False, True])
        assert np.array_equal(arr[mask, 2], np.array([2, 10]))


class TestSpecialIndices:
    """Tests for special indexing objects like ellipsis and newaxis."""
    
    def test_ellipsis_indexing(self):
        """Test ellipsis (...) in indexing."""
        arr = np.arange(24).reshape(2, 3, 4)
        
        # Ellipsis at start
        assert np.array_equal(arr[..., 0], arr[:, :, 0])
        
        # Ellipsis in middle
        assert np.array_equal(arr[0, ..., 0], arr[0, :, 0])
        
        # Multiple ellipsis
        with pytest.raises(IndexError):
            _ = arr[..., 0, ...]
    
    def test_newaxis_indexing(self):
        """Test numpy.newaxis for adding dimensions."""
        arr = np.array([1, 2, 3])
        
        # Add new axis at start
        assert arr[np.newaxis, :].shape == (1, 3)
        
        # Add new axis at end
        assert arr[:, np.newaxis].shape == (3, 1)
        
        # Multiple new axes
        assert arr[np.newaxis, :, np.newaxis].shape == (1, 3, 1)


class TestIndexingEdgeCases:
    """Tests for edge cases in array indexing."""
    
    def test_empty_indexing(self):
        """Test indexing with empty arrays."""
        arr = np.array([1, 2, 3, 4, 5])
        
        # Empty boolean array
        empty_bool = np.array([], dtype=bool)
        assert len(arr[empty_bool]) == 0
        
        # Empty integer array
        empty_int = np.array([], dtype=int)
        assert len(arr[empty_int]) == 0
    
    def test_out_of_bounds_indexing(self):
        """Test behavior of out-of-bounds indices."""
        arr = np.array([1, 2, 3])
        
        # Out of bounds with integer indexing raises IndexError
        with pytest.raises(IndexError):
            _ = arr[5]
        
        # Out of bounds with slicing is allowed
        assert len(arr[5:10]) == 0
        
        # Negative indexing
        assert arr[-1] == 3
        with pytest.raises(IndexError):
            _ = arr[-4]
    
    def test_view_vs_copy(self):
        """Test when indexing returns a view vs a copy."""
        arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        
        # Basic slicing returns a view
        view = arr[:2, 1:]
        view[0, 0] = 99
        assert arr[0, 1] == 99  # Original array modified
        
        # Fancy indexing returns a copy
        copy = arr[[0, 1], [1, 2]]
        copy[0] = 100
        assert arr[0, 1] == 99  # Original array not modified
