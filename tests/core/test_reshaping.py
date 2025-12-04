"""
Tests for array reshaping and manipulation operations.

This module contains tests for:
- Reshaping arrays (reshape, resize, flatten, ravel)
- Changing array dimensions (squeeze, expand_dims, newaxis)
- Stacking and splitting arrays
- Rearranging elements (transpose, swapaxes, rollaxis, moveaxis)
- Tiling and repeating arrays
"""
import numpy as np
import pytest

class TestReshapeOperations:
    """Tests for basic reshaping operations."""
    
    def test_reshape(self):
        """Test the reshape method."""
        arr = np.arange(12)
        
        # Basic reshape
        reshaped = arr.reshape(3, 4)
        assert reshaped.shape == (3, 4)
        assert np.array_equal(reshaped, np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]))
        
        # Using -1 for automatic dimension calculation
        assert arr.reshape(3, -1).shape == (3, 4)
        assert arr.reshape(-1, 3).shape == (4, 3)
        
        # Reshape with order parameter
        assert np.array_equal(
            arr.reshape(3, 4, order='F'),
            np.array([[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]])
        )
        
        # Invalid reshape should raise ValueError
        with pytest.raises(ValueError):
            arr.reshape(5, 3)  # 5*3 != 12
    
    def test_resize(self):
        """Test the resize method."""
        arr = np.array([[1, 2], [3, 4]])
        
        # Larger size (pads with repeated copies in row-major order)
        resized = np.resize(arr, (3, 3))
        expected = np.array([[1, 2, 3], [4, 1, 2], [3, 4, 1]])
        assert np.array_equal(resized, expected)
        
        # Smaller size (truncates)
        resized = np.resize(arr, (1, 3))
        assert np.array_equal(resized, np.array([[1, 2, 3]]))
        
        # Resize with refcheck=False (avoids reference check)
        resized = np.resize(arr, (3, 3))
        assert resized.shape == (3, 3)


class TestFlatteningOperations:
    """Tests for array flattening operations."""
    
    def test_flatten(self):
        """Test the flatten method."""
        arr = np.array([[1, 2], [3, 4]])
        
        # Default flatten (row-major order)
        assert np.array_equal(arr.flatten(), np.array([1, 2, 3, 4]))
        
        # Column-major order
        assert np.array_equal(
            arr.flatten(order='F'),
            np.array([1, 3, 2, 4])
        )
        
        # Flatten returns a copy
        flattened = arr.flatten()
        flattened[0] = 99
        assert arr[0, 0] == 1  # Original not modified
    
    def test_ravel(self):
        """Test the ravel function and method."""
        arr = np.array([[1, 2], [3, 4]])
        
        # Function and method should be equivalent
        assert np.array_equal(arr.ravel(), np.ravel(arr))
        
        # Ravel returns a view when possible
        raveled = arr.ravel()
        raveled[0] = 99
        assert arr[0, 0] == 99  # Original modified (view)
        
        # Different memory order
        # Note: ravel with order='F' will use Fortran order (column-major)
        # but the actual values will reflect the modified array
        assert np.array_equal(
            arr.ravel(order='F'),
            np.array([99, 3, 2, 4])
        )


class TestDimensionOperations:
    """Tests for operations that change array dimensions."""
    
    def test_squeeze(self):
        """Test the squeeze function and method."""
        arr = np.array([[[1, 2, 3]]])  # Shape (1, 1, 3)
        
        # Default removes all length-1 dimensions
        squeezed = np.squeeze(arr)
        assert squeezed.shape == (3,)
        assert np.array_equal(squeezed, np.array([1, 2, 3]))
        
        # Remove specific dimension
        squeezed = np.squeeze(arr, axis=0)
        assert squeezed.shape == (1, 3)
        
        # Squeeze non-1 dimension raises ValueError
        with pytest.raises(ValueError):
            np.squeeze(arr, axis=2)
    
    def test_expand_dims(self):
        """Test the expand_dims function."""
        arr = np.array([1, 2, 3])
        
        # Add dimension at start
        expanded = np.expand_dims(arr, axis=0)
        assert expanded.shape == (1, 3)
        
        # Add dimension at end
        expanded = np.expand_dims(arr, axis=1)
        assert expanded.shape == (3, 1)
        
        # Negative axis
        expanded = np.expand_dims(arr, axis=-1)
        assert expanded.shape == (3, 1)
    
    def test_newaxis(self):
        """Test the use of np.newaxis."""
        arr = np.array([1, 2, 3])
        
        # Add new axis at start
        assert arr[np.newaxis, :].shape == (1, 3)
        
        # Add new axis at end
        assert arr[:, np.newaxis].shape == (3, 1)
        
        # Multiple new axes
        assert arr[np.newaxis, :, np.newaxis].shape == (1, 3, 1)


class TestStackingOperations:
    """Tests for array stacking and splitting."""
    
    def test_stack(self):
        """Test the stack function."""
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        
        # Stack along new axis (default axis=0)
        stacked = np.stack((a, b))
        assert stacked.shape == (2, 3)
        assert np.array_equal(stacked, np.array([[1, 2, 3], [4, 5, 6]]))
        
        # Stack along second axis
        stacked = np.stack((a, b), axis=1)
        assert stacked.shape == (3, 2)
        assert np.array_equal(stacked, np.array([[1, 4], [2, 5], [3, 6]]))
    
    def test_hstack_vstack(self):
        """Test horizontal and vertical stacking."""
        a = np.array([1, 2, 3])
        b = np.array([4, 5, 6])
        
        # hstack stacks horizontally (column-wise)
        hstacked = np.hstack((a, b))
        assert np.array_equal(hstacked, np.array([1, 2, 3, 4, 5, 6]))
        
        # vstack stacks vertically (row-wise)
        vstacked = np.vstack((a, b))
        assert np.array_equal(vstacked, np.array([[1, 2, 3], [4, 5, 6]]))
    
    def test_split(self):
        """Test array splitting operations."""
        arr = np.array([1, 2, 3, 4, 5, 6])
        
        # Split into equal parts
        parts = np.array_split(arr, 3)
        assert len(parts) == 3
        assert np.array_equal(parts[0], np.array([1, 2]))
        assert np.array_equal(parts[1], np.array([3, 4]))
        assert np.array_equal(parts[2], np.array([5, 6]))
        
        # Split at specific indices
        parts = np.split(arr, [2, 5])
        assert len(parts) == 3
        assert np.array_equal(parts[0], np.array([1, 2]))
        assert np.array_equal(parts[1], np.array([3, 4, 5]))
        assert np.array_equal(parts[2], np.array([6]))


class TestAxisRearrangement:
    """Tests for rearranging array axes."""
    
    def test_transpose(self):
        """Test the transpose function and method."""
        arr = np.array([[1, 2], [3, 4]])
        
        # 2D transpose
        transposed = arr.T
        assert np.array_equal(transposed, np.array([[1, 3], [2, 4]]))
        
        # Transpose with axes parameter (swap first two dimensions)
        arr_3d = np.arange(8).reshape(2, 2, 2)
        transposed = np.transpose(arr_3d, (1, 0, 2))
        assert transposed.shape == (2, 2, 2)
        assert transposed[0, 0, 0] == 0  # First element remains the same
        assert transposed[1, 0, 0] == 2  # Second element from first dimension
    
    def test_swapaxes(self):
        """Test the swapaxes function."""
        arr = np.array([[[0, 1], [2, 3]], [[4, 5], [6, 7]]])
        
        # Swap first and second axes
        swapped = np.swapaxes(arr, 0, 1)
        assert swapped.shape == (2, 2, 2)
        assert np.array_equal(swapped[0, 0], arr[0, 0])
        assert np.array_equal(swapped[0, 1], arr[1, 0])
        
        # Swap last two axes
        swapped = np.swapaxes(arr, -1, -2)
        assert np.array_equal(swapped[0], arr[0].T)
    
    def test_moveaxis(self):
        """Test the moveaxis function."""
        arr = np.zeros((3, 4, 5))
        
        # Move axis 0 to end
        moved = np.moveaxis(arr, 0, -1)
        assert moved.shape == (4, 5, 3)
        
        # Move last axis to position 0
        moved = np.moveaxis(arr, -1, 0)
        assert moved.shape == (5, 3, 4)
        
        # Multiple axes
        moved = np.moveaxis(arr, [0, 1], [-1, -2])
        assert moved.shape == (5, 4, 3)


class TestTilingAndRepeating:
    """Tests for tiling and repeating array elements."""
    
    def test_tile(self):
        """Test the tile function."""
        arr = np.array([1, 2, 3])
        
        # Tile along first dimension
        tiled = np.tile(arr, 2)
        assert np.array_equal(tiled, np.array([1, 2, 3, 1, 2, 3]))
        
        # 2D tiling
        tiled = np.tile(arr, (2, 1))
        assert np.array_equal(tiled, np.array([[1, 2, 3], [1, 2, 3]]))
        
        # 2D input with 2D tiling
        arr_2d = np.array([[1, 2], [3, 4]])
        tiled = np.tile(arr_2d, (2, 3))
        assert tiled.shape == (4, 6)
    
    def test_repeat(self):
        """Test the repeat function and method."""
        arr = np.array([1, 2, 3])
        
        # Repeat each element
        repeated = np.repeat(arr, 2)
        assert np.array_equal(repeated, np.array([1, 1, 2, 2, 3, 3]))
        
        # Different repeats per element
        repeated = np.repeat(arr, [1, 2, 3])
        assert np.array_equal(repeated, np.array([1, 2, 2, 3, 3, 3]))
        
        # 2D array with axis
        arr_2d = np.array([[1, 2], [3, 4]])
        repeated = np.repeat(arr_2d, 2, axis=0)
        assert repeated.shape == (4, 2)
        assert np.array_equal(repeated, np.array([[1, 2], [1, 2], [3, 4], [3, 4]]))
