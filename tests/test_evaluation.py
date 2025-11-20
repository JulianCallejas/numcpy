"""
Tests for the MCP evaluation engine.
"""

import math
import pytest
import numpy as np

from numcpymcp.evaluation import (
    EvaluationEngine,
    EvaluationResult,
    ArraySizeError,
    validate_array_sizes,
    format_result,
    format_error,
)

# Test data
SIMPLE_EXPRESSIONS = [
    ("2 + 2", 4),
    ("10 - 5", 5),
    ("6 * 7", 42),
    ("15 / 3", 5.0),
    ("2 ** 10", 1024),
    ("math.sqrt(16)", 4.0),
    ("math.sin(math.pi / 2)", 1.0),
    ("[1, 2, 3][1]", 2),
    ("{'a': 1, 'b': 2}['b']", 2),
]

NUMPY_EXPRESSIONS = [
    ("np.array([1, 2, 3])", [1, 2, 3]),
    ("np.sum([1, 2, 3])", 6),
    ("np.mean([1, 2, 3, 4])", 2.5),
    ("np.ones((2, 2)).tolist()", [[1.0, 1.0], [1.0, 1.0]]),
]

INVALID_EXPRESSIONS = [
    "1 / 0",
    "math.sqrt(-1)",
    "np.array([1, 2, 'a'])",
    "undefined_variable",
    "open('file.txt')",
]

# Fixtures
@pytest.fixture
def evaluation_engine():
    """Create an evaluation engine for testing."""
    return EvaluationEngine()

# Test cases
def test_evaluate_simple_expressions(evaluation_engine):
    """Test evaluation of simple mathematical expressions."""
    for expr, expected in SIMPLE_EXPRESSIONS:
        result = evaluation_engine.evaluate(expr)
        assert result.success is True
        assert result.result['value'] == expected

def test_evaluate_numpy_expressions(evaluation_engine):
    """Test evaluation of NumPy expressions."""
    for expr, expected in NUMPY_EXPRESSIONS:
        result = evaluation_engine.evaluate(expr)
        assert result.success is True
        assert result.result['value'] == expected

def test_evaluate_with_context(evaluation_engine):
    """Test evaluation with variable context."""
    context = {'x': 10, 'y': 20, 'z': [1, 2, 3]}
    
    # Test with variables
    result = evaluation_engine.evaluate("x + y", context=context)
    assert result.success is True
    assert result.result['value'] == 30
    
    # Test with list indexing
    result = evaluation_engine.evaluate("z[1]", context=context)
    assert result.success is True
    assert result.result['value'] == 2

def test_evaluate_invalid_expressions(evaluation_engine):
    """Test handling of invalid expressions."""
    for expr in INVALID_EXPRESSIONS:
        result = evaluation_engine.evaluate(expr)
        assert result.success is False
        assert 'error' in result.__dict__
        assert result.error is not None

def test_validate_array_sizes():
    """Test array size validation."""
    # Test valid array
    small_array = np.ones((10, 10))  # 100 elements
    validate_array_sizes(small_array, max_size=1000)
    
    # Test invalid array
    large_array = np.ones((1000, 1000))  # 1,000,000 elements
    with pytest.raises(ArraySizeError):
        validate_array_sizes(large_array, max_size=1000)
    
    # Test with non-array input
    validate_array_sizes([1, 2, 3], max_size=10)
    
    # Test with None
    validate_array_sizes(None)

def test_format_result():
    """Test result formatting."""
    # Test with number
    result = format_result(42)
    assert result == {'type': 'number', 'value': 42, 'is_float': False, 'is_integer': True}
    
    # Test with string
    result = format_result("test")
    assert result == {'type': 'string', 'value': 'test'}
    
    # Test with array
    arr = np.array([1, 2, 3])
    result = format_result(arr)
    assert result['type'] == 'array'
    assert result['data'] == [1, 2, 3]
    assert result['metadata']['size'] == 3
    assert result['metadata']['dtype'] == 'int64'

def test_format_error():
    """Test error formatting."""
    # Test with basic exception
    error = ValueError("Test error")
    result = format_error(error)
    assert result['code'] == -32000
    assert result['message'] == 'Test error'
    assert result['type'] == 'ValueError'
    
    # Test with custom error code
    class CustomError(Exception):
        def __init__(self, message, code):
            self.message = message
            self.code = code
            super().__init__(message)
    
    error = CustomError("Custom error", 123)
    result = format_error(error)
    assert result['code'] == 123
    assert result['message'] == 'Custom error'
    assert result['type'] == 'CustomError'

def test_operation_tree_generation(evaluation_engine):
    """Test generation of operation trees."""
    # Test with simple expression
    tree = evaluation_engine.generate_operation_tree("2 + 3 * x", {'x': 5})
    assert tree['type'] == 'binary_operation'
    assert tree['operator'] == 'Add'
    assert tree['left']['type'] == 'constant'
    assert tree['left']['value'] == 2
    assert tree['right']['type'] == 'binary_operation'
    assert tree['right']['operator'] == 'Mult'
    assert tree['right']['left']['type'] == 'constant'
    assert tree['right']['left']['value'] == 3
    assert tree['right']['right']['type'] == 'variable'
    assert tree['right']['right']['name'] == 'x'
    assert tree['right']['right']['value'] == 5

def test_array_validation():
    """Test array validation with different input types."""
    # Test with list
    validate_array_sizes([1, 2, 3], max_size=10)
    
    # Test with tuple
    validate_array_sizes((1, 2, 3), max_size=10)
    
    # Test with invalid type
    with pytest.raises(TypeError):
        validate_array_sizes("not an array", max_size=10)

def test_array_shape_validation():
    """Test array shape validation."""
    from numcpymcp.evaluation.validator import validate_array_shapes
    
    # Test compatible shapes
    arr1 = np.ones((2, 3))
    arr2 = np.ones((2, 3))
    shapes = validate_array_shapes(arr1, arr2, broadcast_ok=False)
    assert shapes == ((2, 3), (2, 3))
    
    # Test broadcasting
    arr1 = np.ones((2, 3))
    arr2 = np.ones(3)
    shapes = validate_array_shapes(arr1, arr2, broadcast_ok=True)
    assert shapes == ((2, 3), (3,))
    
    # Test incompatible shapes
    with pytest.raises(ValueError):
        validate_array_shapes(np.ones((2, 3)), np.ones((3, 2)), broadcast_ok=False)

def test_array_info():
    """Test array information extraction."""
    from numcpymcp.evaluation.validator import get_array_info
    
    # Test with NumPy array
    arr = np.array([1, 2, 3, 4, 5])
    info = get_array_info(arr)
    assert info['type'] == 'array'
    assert info['shape'] == (5,)
    assert info['size'] == 5
    assert info['dtype'] == 'int64'
    assert info['is_numeric'] is True
    assert info['min'] == 1
    assert info['max'] == 5
    assert info['mean'] == 3.0
    
    # Test with Python list
    info = get_array_info([1, 2, 3])
    assert info['type'] == 'array'
    assert info['shape'] == (3,)
    
    # Test with scalar
    info = get_array_info(42)
    assert info['type'] == 'int'
    assert info['is_numeric'] is True
    assert info['size'] == 1

def test_json_serialization():
    """Test JSON serialization of results."""
    from numcpymcp.evaluation.formatter import to_json_serializable, MCPEncoder
    import json
    
    # Test with NumPy array
    arr = np.array([1, 2, 3])
    serialized = to_json_serializable(arr)
    assert serialized == [1, 2, 3]
    
    # Test with NumPy scalar
    assert to_json_serializable(np.int64(42)) == 42
    assert to_json_serializable(np.float64(3.14)) == 3.14
    assert to_json_serializable(np.bool_(True)) is True
    
    # Test with MCPEncoder
    data = {
        'array': np.array([1, 2, 3]),
        'scalar': np.float64(1.23),
        'nested': {'value': np.int32(42)}
    }
    json_str = json.dumps(data, cls=MCPEncoder)
    assert '"array": [1, 2, 3]' in json_str
    assert '"scalar": 1.23' in json_str
    assert '"nested": {"value": 42}' in json_str
