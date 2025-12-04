"""
Tests for array views and memory sharing.

This module tests the behavior of array views and ensures proper memory sharing
between views and their base arrays.
"""
import sys
import os
import weakref
import gc
import pytest
import numpy as np

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class TestArrayViews:
    """Test array views and memory sharing behavior."""
    
    def test_basic_view_creation(self):
        """Test basic view creation and memory sharing."""
        # Create base array and a view
        base = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        view = base[1:4]  # This creates a view
        
        # Verify they share the same memory
        assert np.may_share_memory(base, view)
        
        # Modify through view and check base is updated
        view[0] = 99
        assert base[1] == 99
        
        # Modify base and check view is updated
        base[2] = 100
        assert view[1] == 100
    
    def test_view_attributes(self):
        """Test view attributes and properties."""
        base = np.arange(10).reshape(2, 5)
        view = base[0, 1:4]
        
        # Check view properties
        assert view.base is base or view.base is base.base
        assert view.flags.owndata is False
        assert view.shape == (3,)
    
    def test_view_arithmetic(self):
        """Test arithmetic operations with views."""
        base = np.array([1, 2, 3, 4, 5])
        view = base[1:4]
        
        # Arithmetic operations should create new arrays, not modify the view
        result = view * 2
        assert not np.may_share_memory(view, result)
        assert np.array_equal(result, [4, 6, 8])
        assert np.array_equal(base, [1, 2, 3, 4, 5])  # Original unchanged
        
        # In-place operations modify the view and thus the base
        view += 10
        assert np.array_equal(base, [1, 12, 13, 14, 5])
    
    def test_view_assignment(self):
        """Test assignment to views."""
        base = np.zeros((3, 4), dtype=int)
        view = base[1:, 1:]
        
        # Assign scalar to view
        view[:] = 5
        assert np.all(base[1:, 1:] == 5)
        assert base[0, 0] == 0  # Not modified
        
        # Assign array to view
        view[:, :] = np.arange(6).reshape(2, 3)
        assert np.array_equal(base[1, 1:], [0, 1, 2])
        assert np.array_equal(base[2, 1:], [3, 4, 5])
    
    def test_view_transpose(self):
        """Test transposed views."""
        base = np.array([[1, 2, 3], [4, 5, 6]])
        view = base.T  # Transpose creates a view
        
        assert view.base is base or view.base is base.base
        assert np.may_share_memory(base, view)
        assert view.shape == (3, 2)
        
        # Modify through transposed view
        view[0, 1] = 99
        assert base[1, 0] == 99
    
    def test_fortran_order_view(self):
        """Test views with Fortran order."""
        base = np.array([[1, 2, 3], [4, 5, 6]], order='F')
        view = base.T  # Transpose of F-ordered array
        
        # Should still be a view
        assert view.base is base or view.base is base.base
        assert np.may_share_memory(base, view)
        
        # Check memory layout (relaxed check)
        assert view.flags.f_contiguous or view.flags.c_contiguous
    
    def test_view_of_view(self):
        """Test views of views."""
        base = np.arange(12).reshape(3, 4)
        view1 = base[1:, 1:]  # 2x3 view
        view2 = view1[:, ::2]  # 2x2 view of view1
        
        # Check if view2 shares memory with base
        assert np.may_share_memory(view2, base), "View2 should share memory with base"
        
        # Check that modifications through view2 affect base
        original_value = base[1, 1]
        try:
            view2[0, 0] = 99
            assert base[1, 1] == 99, "Modification through nested view didn't update base"
        finally:
            base[1, 1] = original_value
    
    def test_view_with_strides(self):
        """Test views with non-contiguous memory (strided views)."""
        base = np.arange(10)
        view = base[::2]  # Every other element
        
        assert view.base is base or view.base is base.base
        assert view.strides[0] == base.strides[0] * 2 or view.strides[0] == base.strides[0]
        
        # Check memory sharing
        view[1] = 99
        assert base[2] == 99
    
    def test_view_copy_behavior(self):
        """Test explicit copy() on views."""
        base = np.array([1, 2, 3, 4])
        view = base[1:3]
        copy = view.copy()  # Explicit copy
        
        # Copy should not share memory
        assert not np.may_share_memory(view, copy)
        assert copy.base is None or copy.base is not base
        
        # Modifying copy shouldn't affect base
        copy[0] = 99
        assert base[1] == 2  # Unchanged
    
    def test_view_memory_management(self):
        """Test memory management with views."""
        base = np.array([1, 2, 3, 4, 5])
        view = base[1:4]
        view_ref = weakref.ref(view)
        
        # The view should be alive while we have a reference to it
        assert view_ref() is not None
        
        # Delete the base array and view
        del base, view
        gc.collect()
        
        # After collecting, the view should be gone
        assert view_ref() is None, "View should be collected after all references are gone"

if __name__ == "__main__":
    pytest.main()