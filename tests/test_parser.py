"""Tests for the MCP expression parser and validator."""

import ast
import math
import pytest
from numcpymcp.parser.exceptions import NameNotDefinedError, FunctionCallError
import numpy as np

from numcpymcp.parser import (
    parse_expression,
    validate_expression,
    evaluate_expression,
    ExpressionError,
    InvalidExpressionError,
    UnsupportedOperationError,
    UnauthorizedAccessError,
    FunctionCallError,
)
from numcpymcp.parser.parser import (
    SAFE_BUILTINS,
    SAFE_MATH,
    SAFE_NUMPY,
    ExpressionValidator,
    ExpressionEvaluator,
)

# Test cases for valid expressions
VALID_EXPRESSIONS = [
    # Basic arithmetic
    '1 + 2 * 3',
    '(1 + 2) * 3',
    '-x + y * 2',
    'x ** 2 + y ** 2',
    
    # Function calls
    'abs(-5)',
    'max(1, 2, 3)',
    'min(x, y, z)',
    'sum([1, 2, 3, 4])',
    
    # Math functions
    'math.sqrt(16)',
    'math.sin(math.pi / 2)',
    'math.log(100, 10)',
    'math.pow(2, 3)',
    
    # Numpy operations
    'np.array([1, 2, 3])',
    'np.linspace(0, 1, 10)',
    'np.sum(np.array([1, 2, 3, 4]))',
    'np.mean([1, 2, 3, 4, 5])',
    
    # Comparisons and boolean logic
    'x > 0 and y < 10',
    'x == 0 or y != 1',
    'x in [1, 2, 3]',
    'x not in [1, 2, 3]',
]

# Test cases for invalid expressions
INVALID_EXPRESSIONS = [
    # Syntax errors
    '1 + ',  # Incomplete expression
    'x = 5',  # Assignment not allowed
    'import os',  # Import statement not allowed
    'def foo(): pass',  # Function definition not allowed
    
    # Unauthorized access
    'open("file.txt")',  # Dangerous built-in
    '__import__("os")',  # Dangerous built-in
    'os.system("ls")',  # Unauthorized module
    'math.__file__',  # Access to private attribute
    
    # Unsupported operations
    'lambda x: x + 1',  # Lambda not supported
    '[x for x in range(10)]',  # List comprehension not supported
    '{x: x**2 for x in range(5)}',  # Dict comprehension not supported
    'x if x > 0 else 0',  # Ternary not supported in this version
]

# Test cases for evaluation
EVALUATION_CASES = [
    # Basic arithmetic
    ('1 + 2 * 3', {}, 7),
    ('(1 + 2) * 3', {}, 9),
    ('-x + y * 2', {'x': 5, 'y': 3}, 1),
    ('x ** 2 + y ** 2', {'x': 3, 'y': 4}, 25),
    
    # Function calls
    ('abs(-5)', {}, 5),
    ('max(1, 2, 3)', {}, 3),
    ('min(x, y, z)', {'x': 5, 'y': 3, 'z': 7}, 3),
    ('sum([1, 2, 3, 4])', {}, 10),
    
    # Math functions
    ('math.sqrt(16)', {}, 4.0),
    ('math.sin(math.pi / 2)', {}, 1.0),
    ('math.log(100, 10)', {}, 2.0),
    ('math.pow(2, 3)', {}, 8.0),
    
    # Numpy operations
    ('np.array([1, 2, 3])[1]', {}, 2),
    ('np.linspace(0, 1, 3).tolist()', {}, [0.0, 0.5, 1.0]),
    ('np.sum(np.array([1, 2, 3, 4]))', {}, 10),
    ('np.mean([1, 2, 3, 4, 5])', {}, 3.0),
    
    # Comparisons and boolean logic
    ('x > 0 and y < 10', {'x': 1, 'y': 5}, True),
    ('x == 0 or y != 1', {'x': 0, 'y': 2}, True),
    ('x in [1, 2, 3]', {'x': 2}, True),
    ('x not in [1, 2, 3]', {'x': 5}, True),
]

# Test cases for error conditions
ERROR_CASES = [
    # Undefined variables
    ('x + y', {}, NameNotDefinedError),
    ('math.sqrt(x)', {}, NameNotDefinedError),
    
    # Type errors
    ('1 + "a"', {}, FunctionCallError),
    ('math.sqrt("string")', {}, FunctionCallError),
    
    # Math domain errors
    ('math.sqrt(-1)', {}, FunctionCallError),
    ('math.log(-1)', {}, FunctionCallError),
    
    # Index errors
    ('[1, 2, 3][10]', {}, IndexError),
    
    # Zero division
    ('1 / 0', {}, ZeroDivisionError),
]

class TestExpressionParser:
    """Tests for the expression parser."""
    
    @pytest.mark.parametrize('expr', VALID_EXPRESSIONS)
    def test_parse_valid_expression(self, expr):
        """Test that valid expressions can be parsed."""
        node = parse_expression(expr)
        assert isinstance(node, ast.AST)
    
    @pytest.mark.parametrize('expr', INVALID_EXPRESSIONS)
    def test_parse_invalid_expression(self, expr):
        """Test that invalid expressions raise appropriate exceptions."""
        with pytest.raises((SyntaxError, UnauthorizedAccessError, UnsupportedOperationError)):
            node = parse_expression(expr)
            # For cases where parsing succeeds but validation should fail
            validate_expression(node)
    
    @pytest.mark.parametrize('expr,context,expected', EVALUATION_CASES)
    def test_evaluate_expression(self, expr, context, expected):
        """Test that expressions are evaluated correctly."""
        result = evaluate_expression(expr, context=context)
        if isinstance(expected, float):
            assert abs(result - expected) < 1e-10
        elif hasattr(expected, 'tolist'):  # For numpy arrays
            assert result.tolist() == expected.tolist()
        else:
            assert result == expected
    
    @pytest.mark.parametrize('expr,context,error_type', ERROR_CASES)
    def test_evaluate_expression_errors(self, expr, context, error_type):
        """Test that invalid expressions raise appropriate exceptions."""
        with pytest.raises(error_type):
            evaluate_expression(expr, context=context)
    
    def test_custom_allowed_modules(self):
        """Test that custom allowed modules work correctly."""
        # Define a custom module with allowed functions
        custom_module = {
            'custom': {
                'add': lambda x, y: x + y,
                'multiply': lambda x, y: x * y,
                'PI': 3.14,
            }
        }
        
        # Test with custom module
        result = evaluate_expression(
            'custom.add(2, custom.multiply(3, 4))',
            allowed_modules=custom_module
        )
        assert result == 14
        
        # Test with custom constant
        result = evaluate_expression(
            'custom.PI * 2',
            allowed_modules=custom_module
        )
        assert abs(result - 6.28) < 1e-10
        
        # Test that unauthorized access is blocked
        with pytest.raises(UnauthorizedAccessError):
            evaluate_expression('custom.private_func(1, 2, 3)', allowed_modules=custom_module)
    
    def test_expression_with_numpy(self):
        """Test expressions using NumPy functions."""
        # Simple array operation
        result = evaluate_expression('np.sum(np.array([1, 2, 3, 4]))')
        assert result == 10
        
        # More complex operation
        result = evaluate_expression('np.mean(np.power(np.array([1, 2, 3]), 2))')
        assert abs(result - 4.666666666666667) < 1e-10
        
        # With variables
        context = {'x': np.array([1, 2, 3]), 'y': 2}
        result = evaluate_expression('np.sum(x ** y)', context=context)
        assert result == 14
    
    def test_expression_with_math(self):
        """Test expressions using math functions."""
        result = evaluate_expression('math.sqrt(16) + math.pow(2, 3)')
        assert result == 12.0
        
        result = evaluate_expression('math.sin(math.pi / 2)')
        assert abs(result - 1.0) < 1e-10
    
    def test_expression_with_variables(self):
        """Test expressions with variables."""
        context = {'x': 5, 'y': 3, 'z': 2}
        
        result = evaluate_expression('x + y * z', context=context)
        assert result == 11
        
        result = evaluate_expression('(x + y) * z', context=context)
        assert result == 16
        
        result = evaluate_expression('x ** z + y', context=context)
        assert result == 28
    
    def test_expression_with_comparisons(self):
        """Test expressions with comparison operators."""
        context = {'x': 5, 'y': 3}
        
        assert evaluate_expression('x > y', context=context) is True
        assert evaluate_expression('x < y', context=context) is False
        assert evaluate_expression('x == 5', context=context) is True
        assert evaluate_expression('x != y', context=context) is True
        assert evaluate_expression('x >= 5', context=context) is True
        assert evaluate_expression('y <= 3', context=context) is True
    
    def test_expression_with_boolean_logic(self):
        """Test expressions with boolean logic."""
        context = {'x': 5, 'y': 3, 'z': 0}
        
        assert evaluate_expression('x > 0 and y > 0', context=context) is True
        assert evaluate_expression('x > 0 and z > 0', context=context) is False
        assert evaluate_expression('x > 0 or z > 0', context=context) is True
        assert evaluate_expression('not (x > 0)', context=context) is False
    
    def test_expression_with_lists(self):
        """Test expressions with list operations."""
        context = {'x': [1, 2, 3], 'y': 2}
        
        assert evaluate_expression('len(x)', context=context) == 3
        assert evaluate_expression('x[1]', context=context) == 2
        assert evaluate_expression('y in x', context=context) is True
        assert evaluate_expression('4 in x', context=context) is False
    
    def test_expression_with_dicts(self):
        """Test expressions with dictionary operations."""
        context = {'d': {'a': 1, 'b': 2, 'c': 3}, 'key': 'b'}
        
        assert evaluate_expression("d['a']", context=context) == 1
        assert evaluate_expression('d[key]', context=context) == 2
        assert evaluate_expression("'a' in d", context=context) is True
        assert evaluate_expression("'x' in d", context=context) is False


class TestExpressionValidator:
    """Tests for the ExpressionValidator class."""
    
    def test_validate_allowed_operations(self):
        """Test that allowed operations pass validation."""
        validator = ExpressionValidator()
        
        # Test basic arithmetic
        node = parse_expression('1 + 2 * 3')
        validator.visit(node)  # Should not raise
        
        # Test function calls
        node = parse_expression('max(1, 2, 3)')
        validator.visit(node)  # Should not raise
        
        # Test with allowed modules
        validator = ExpressionValidator(allowed_modules={'math': SAFE_MATH})
        node = parse_expression('math.sqrt(16)')
        validator.visit(node)  # Should not raise
    
    def test_validate_unauthorized_access(self):
        """Test that unauthorized access is caught."""
        validator = ExpressionValidator()
        
        # Test unauthorized built-in
        node = parse_expression('open("file.txt")')
        with pytest.raises(UnauthorizedAccessError):
            validator.visit(node)
        
        # Test unauthorized module
        node = parse_expression('os.system("ls")')
        with pytest.raises(UnauthorizedAccessError):
            validator.visit(node)
        
        # Test unauthorized attribute access
        node = parse_expression('math.__file__')
        with pytest.raises(UnauthorizedAccessError):
            validator.visit(node)
    
    def test_validate_unsupported_operations(self):
        """Test that unsupported operations are caught."""
        validator = ExpressionValidator()
        
        # Test lambda
        node = parse_expression('lambda x: x + 1')
        with pytest.raises(UnsupportedOperationError):
            validator.visit(node)
        
        # Test list comprehension
        node = parse_expression('[x for x in range(10)]')
        with pytest.raises(UnsupportedOperationError):
            validator.visit(node)
        
        # Test function definition
        node = parse_expression('def foo(): pass')
        with pytest.raises(UnsupportedOperationError):
            validator.visit(node)


class TestExpressionEvaluator:
    """Tests for the ExpressionEvaluator class."""
    
    def test_evaluate_basic_arithmetic(self):
        """Test evaluation of basic arithmetic expressions."""
        context = {'x': 5, 'y': 3}
        evaluator = ExpressionEvaluator(context=context)
        
        # Test addition
        node = parse_expression('x + y')
        assert evaluator.evaluate(node) == 8
        
        # Test multiplication
        node = parse_expression('x * y')
        assert evaluator.evaluate(node) == 15
        
        # Test exponentiation
        node = parse_expression('x ** y')
        assert evaluator.evaluate(node) == 125
    
    def test_evaluate_function_calls(self):
        """Test evaluation of function calls."""
        context = {'x': [1, 2, 3, 4, 5]}
        evaluator = ExpressionEvaluator(context=context)
        
        # Test built-in functions
        node = parse_expression('sum(x)')
        assert evaluator.evaluate(node) == 15
        
        # Test with multiple arguments
        node = parse_expression('max(1, 2, 3, 4, 5)')
        assert evaluator.evaluate(node) == 5
        
        # Test with keyword arguments
        node = parse_expression('round(3.14159, ndigits=2)')
        assert evaluator.evaluate(node) == 3.14
    
    def test_evaluate_with_math_module(self):
        """Test evaluation with math module functions."""
        evaluator = ExpressionEvaluator()
        
        # Test math functions
        node = parse_expression('math.sqrt(16)')
        assert evaluator.evaluate(node) == 4.0
        
        node = parse_expression('math.sin(math.pi / 2)')
        assert abs(evaluator.evaluate(node) - 1.0) < 1e-10
    
    def test_evaluate_with_numpy(self):
        """Test evaluation with NumPy functions."""
        evaluator = ExpressionEvaluator()
        
        # Test NumPy array operations
        node = parse_expression('np.sum(np.array([1, 2, 3, 4]))')
        assert evaluator.evaluate(node) == 10
        
        # Test with mathematical operations
        node = parse_expression('np.mean(np.power(np.array([1, 2, 3]), 2))')
        assert abs(evaluator.evaluate(node) - 4.666666666666667) < 1e-10
    
    def test_evaluate_with_comparisons(self):
        """Test evaluation of comparison operations."""
        context = {'x': 5, 'y': 3}
        evaluator = ExpressionEvaluator(context=context)
        
        # Test equality
        node = parse_expression('x == 5')
        assert evaluator.evaluate(node) is True
        
        # Test inequality
        node = parse_expression('x != y')
        assert evaluator.evaluate(node) is True
        
        # Test greater than
        node = parse_expression('x > y')
        assert evaluator.evaluate(node) is True
        
        # Test less than or equal
        node = parse_expression('y <= 3')
        assert evaluator.evaluate(node) is True
    
    def test_evaluate_with_boolean_logic(self):
        """Test evaluation of boolean logic."""
        context = {'x': 5, 'y': 3, 'z': 0}
        evaluator = ExpressionEvaluator(context=context)
        
        # Test AND
        node = parse_expression('x > 0 and y > 0')
        assert evaluator.evaluate(node) is True
        
        # Test OR
        node = parse_expression('x > 0 or z > 0')
        assert evaluator.evaluate(node) is True
        
        # Test NOT
        node = parse_expression('not (z > 0)')
        assert evaluator.evaluate(node) is True
    
    def test_evaluate_with_lists_and_dicts(self):
        """Test evaluation with lists and dictionaries."""
        context = {
            'numbers': [1, 2, 3, 4, 5],
            'person': {'name': 'Alice', 'age': 30}
        }
        evaluator = ExpressionEvaluator(context=context)
        
        # Test list operations
        node = parse_expression('len(numbers)')
        assert evaluator.evaluate(node) == 5
        
        node = parse_expression('numbers[1]')
        assert evaluator.evaluate(node) == 2
        
        # Test dictionary operations
        node = parse_expression("person['name']")
        assert evaluator.evaluate(node) == 'Alice'
        
        node = parse_expression("'age' in person")
        assert evaluator.evaluate(node) is True


if __name__ == '__main__':
    pytest.main()
