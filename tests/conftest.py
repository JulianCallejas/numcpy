"""
Test configuration and fixtures for NumPy C implementation tests.
"""
import pytest
import numpy as np

# Common test arrays for reuse across tests
@pytest.fixture(params=[
    # 1D arrays
    ([1, 2, 3, 4],),
    ([1.0, 2.0, 3.0, 4.0],),
    # 2D arrays
    ([[1, 2], [3, 4]],),
    ([[1.0, 2.0], [3.0, 4.0]],),
    # 3D array
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]],),
    # Empty array
    ([],),
])
def array_data(request):
    """Fixture providing various array data for testing."""
    return request.param[0]

# Common dtypes for testing
@pytest.fixture(params=[
    'int8', 'int16', 'int32', 'int64',
    'uint8', 'uint16', 'uint32', 'uint64',
    'float16', 'float32', 'float64',
    'complex64', 'complex128',
])
def dtype_fixture(request):
    """Fixture providing various dtypes for testing."""
    return request.param

# Common shapes for testing
@pytest.fixture(params=[
    (4,),         # 1D
    (2, 2),       # 2D square
    (2, 3),       # 2D non-square
    (2, 2, 2),    # 3D
])
def shape_fixture(request):
    """Fixture providing various array shapes for testing."""
    return request.param
