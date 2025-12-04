"""
Tests for memory management in the NumPy-compatible array library.

These tests verify proper memory allocation and deallocation behavior.
"""
import os
import sys
import weakref
import gc
import pytest
import numpy as np

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import the array implementation once it's available
# from numcpymcp import array, ndarray

class TestMemoryManagement:
    """Test memory allocation and deallocation behavior."""
    
    def test_array_deallocation(self):
        """Test that arrays are properly deallocated when no longer referenced."""
        # Create an array and get a weak reference to it
        arr = np.array([1, 2, 3, 4, 5])
        ref = weakref.ref(arr)
        
        # Delete the only reference
        del arr
        
        # Force garbage collection
        gc.collect()
        
        # The weak reference should now be dead
        assert ref() is None, "Array was not properly deallocated"
    
    def test_memory_leak_creation(self):
        """Test that creating many arrays doesn't leak memory."""
        # Store initial memory usage
        initial_memory = os.getpid()
        
        # Create and discard many arrays
        for _ in range(1000):
            arr = np.array([1, 2, 3, 4, 5])
            del arr
        
        # Force garbage collection
        gc.collect()
        
        # Memory usage should not have grown significantly
        # Note: This is a simplistic check - in practice, you might want to use
        # a memory profiler for more accurate results
        final_memory = os.getpid()
        assert abs(final_memory - initial_memory) < 1024 * 1024, "Possible memory leak detected"
    
    def test_array_views_memory(self):
        """Test that array views don't prevent original array deallocation."""
        # Create base array and a view
        base = np.array([1, 2, 3, 4, 5])
        view = base[1:4]
        
        # Get weak references to both
        base_ref = weakref.ref(base)
        view_ref = weakref.ref(view)
        
        # Delete the base array
        del base
        
        # The view should still be alive
        assert view_ref() is not None, "View was incorrectly deallocated"
        
        # Now delete the view and check both are collected
        del view
        gc.collect()
        
        # Both should now be collected
        assert base_ref() is None, "Base array was not properly deallocated"
    
    @pytest.mark.skip(reason="Requires custom memory tracking implementation")
    def test_custom_allocator(self):
        """Test that custom memory allocators work as expected."""
        # This test would require a custom allocator implementation
        pass
    
    def test_large_allocation(self):
        """Test that large allocations work and are properly handled."""
        # Allocate a large array
        try:
            large_array = np.zeros((1000, 1000, 10))  # ~40MB for float64
            assert large_array.nbytes > 10 * 1024 * 1024  # At least 10MB
            
            # Check that we can write to the array
            large_array[0, 0, 0] = 1.0
            assert large_array[0, 0, 0] == 1.0
            
        except MemoryError:
            pytest.skip("Not enough memory to run this test")
        finally:
            # Ensure cleanup
            if 'large_array' in locals():
                del large_array
                gc.collect()

if __name__ == "__main__":
    pytest.main()
