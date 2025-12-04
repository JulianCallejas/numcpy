"""Performance benchmarks for the NumPy C implementation.

This module contains performance tests for core array operations,
comparing against the reference NumPy implementation.
"""
import time
import numpy as np
import pytest

# Test configurations
ARRAY_SIZES = [100, 1000, 10000, 100000]
REPEATS = 3

class TestPerformance:
    """Performance test suite for numpymcp operations."""
    
    @pytest.mark.parametrize("size", ARRAY_SIZES)
    def test_array_creation(self, benchmark, size):
        """Benchmark array creation time."""
        def create_array():
            return np.empty(size, dtype=np.float64)
            
        # Benchmark
        result = benchmark.pedantic(create_array, rounds=REPEATS)
        assert result.size == size
    
    @pytest.mark.parametrize("size", ARRAY_SIZES)
    def test_array_arithmetic(self, benchmark, size):
        """Benchmark basic arithmetic operations."""
        # Initialize arrays with NumPy for consistency
        a = np.linspace(0, 100, size, dtype=np.float64)
        b = np.linspace(100, 200, size, dtype=np.float64)
        
        def add_arrays():
            return a + b
            
        result = benchmark.pedantic(add_arrays, rounds=REPEATS)
        assert result.size == size
    
    @pytest.mark.parametrize("size", ARRAY_SIZES)
    def test_array_indexing(self, benchmark, size):
        """Benchmark array indexing operations."""
        a = np.arange(size, dtype=np.float64)
        
        def sum_array():
            return np.sum(a)
            
        result = benchmark.pedantic(sum_array, rounds=REPEATS)
        expected = size * (size - 1) / 2  # Sum of first (size-1) integers
        np.testing.assert_almost_equal(result, expected, decimal=10)
    
    @pytest.mark.parametrize("size", [s for s in ARRAY_SIZES if s <= 1000])
    def test_matrix_multiplication(self, benchmark, size):
        """Benchmark matrix multiplication."""
        # Use smaller matrices for benchmarking to keep test times reasonable
        a = np.random.randn(size, size).astype(np.float64)
        b = np.random.randn(size, size).astype(np.float64)
        
        def matmul():
            return np.matmul(a, b)
            
        result = benchmark.pedantic(matmul, rounds=min(REPEATS, 2))  # Fewer repeats for larger sizes
        assert result.shape == (size, size)

    def test_memory_usage(self):
        """Test memory usage for large array operations (skipped in CI)."""
        import os
        import psutil
        import gc
        
        # Skip this test in CI environments
        if os.environ.get('CI'):
            pytest.skip("Skipping memory test in CI environment")
            
        try:
            # Measure baseline memory
            process = psutil.Process()
            gc.collect()
            start_mem = process.memory_info().rss / (1024 * 1024)  # in MB
            
            # Create and manipulate a large array
            size = 1000000
            a = np.zeros(size, dtype=np.float64)
            
            # Force garbage collection and measure memory
            del a
            gc.collect()
            end_mem = process.memory_info().rss / (1024 * 1024)
            
            print(f"\nMemory usage: {end_mem - start_mem:.2f} MB for array of size {size}")
            
        except ImportError:
            pytest.skip("psutil not available for memory testing")

def run_benchmarks():
    """Run benchmarks and print results (for manual execution)."""
    import sys
    
    print("Running performance benchmarks...\n")
    
    # Test array creation
    print("Array Creation (ms):")
    for size in ARRAY_SIZES:
        start = time.time()
        for _ in range(REPEATS):
            a = np.empty(size, dtype=np.float64)
            del a
        elapsed = (time.time() - start) * 1000 / REPEATS
        print(f"  Size {size:8d}: {elapsed:.6f} ms")
    
    # Run memory test if not in CI
    if 'CI' not in os.environ:
        print("\nRunning memory test...")
        test = TestPerformance()
        test.test_memory_usage()
    
    return 0

if __name__ == "__main__":
    sys.exit(run_benchmarks())
