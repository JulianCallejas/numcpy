"""Tests for the MCP evaluation engine."""
import unittest
import numpy as np
from unittest.mock import patch, MagicMock
import asyncio

from numcpymcp.evaluation.engine import (
    EvaluationEngine,
    EvaluationResult,
    EvaluationError,
    ArraySizeError
)

class TestEvaluationResult(unittest.TestCase):
    """Test cases for the EvaluationResult dataclass."""

    def test_successful_result(self):
        """Test successful evaluation result."""
        result = EvaluationResult(
            success=True,
            result=42,
            metadata={'type': 'int'}
        )
        self.assertTrue(result.success)
        self.assertEqual(result.result, 42)
        self.assertIsNone(result.error)
        self.assertEqual(result.metadata['type'], 'int')

    def test_failed_result(self):
        """Test failed evaluation result."""
        error = {'code': -32000, 'message': 'Test error'}
        result = EvaluationResult(
            success=False,
            error=error,
            metadata={'evaluated': False}
        )
        self.assertFalse(result.success)
        self.assertIsNone(result.result)
        self.assertEqual(result.error, error)
        self.assertFalse(result.metadata['evaluated'])


class TestEvaluationEngine(unittest.TestCase):
    """Test cases for the EvaluationEngine class."""

    def setUp(self):
        """Set up test fixtures."""
        self.engine = EvaluationEngine()

    def test_initialization(self):
        """Test engine initialization with default config."""
        self.assertEqual(self.engine.max_array_size, 1_000_000)
        self.assertEqual(self.engine.max_recursion_depth, 10)
        self.assertEqual(self.engine.timeout, 10.0)

    def test_custom_initialization(self):
        """Test engine initialization with custom config."""
        config = {
            'max_array_size': 1000,
            'max_recursion_depth': 5,
            'timeout': 5.0
        }
        engine = EvaluationEngine(config=config)
        self.assertEqual(engine.max_array_size, 1000)
        self.assertEqual(engine.max_recursion_depth, 5)
        self.assertEqual(engine.timeout, 5.0)

    async def test_evaluate_simple_expression(self):
        """Test evaluating a simple arithmetic expression."""
        result = await self.engine.evaluate("2 + 2 * 3")
        self.assertTrue(result.success)
        self.assertEqual(result.result, 8)

    async def test_evaluate_with_context(self):
        """Test evaluation with context variables."""
        context = {'a': 5, 'b': 3}
        result = await self.engine.evaluate("a * b + 2", context)
        self.assertTrue(result.success)
        self.assertEqual(result.result, 17)  # 5*3 + 2 = 17

    async def test_evaluate_numpy_operations(self):
        """Test numpy operations in expressions."""
        result = await self.engine.evaluate("np.array([1, 2, 3]) * 2")
        self.assertTrue(result.success)
        np.testing.assert_array_equal(result.result, [2, 4, 6])

    async def test_evaluate_invalid_expression(self):
        """Test evaluation of invalid expressions."""
        result = await self.engine.evaluate("2 + * 3")
        self.assertFalse(result.success)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.error['code'], -32602)

    async def test_evaluate_unauthorized_access(self):
        """Test evaluation with unauthorized function calls."""
        # Try to access unauthorized built-in function
        result = await self.engine.evaluate("__import__('os').listdir()")
        self.assertFalse(result.success)
        self.assertEqual(result.error['code'], -32602)

    async def test_array_size_validation(self):
        """Test array size validation."""
        # Create a large array that exceeds default size limit
        large_array = "np.ones((1001, 1001))"
        
        # Test with default config (should fail)
        result = await self.engine.evaluate(large_array)
        self.assertFalse(result.success)
        self.assertEqual(result.error['code'], -32602)
        
        # Test with increased size limit
        engine = EvaluationEngine({'max_array_size': 2_000_000})
        result = await engine.evaluate(large_array)
        self.assertTrue(result.success)
        self.assertEqual(result.result.shape, (1001, 1001))

    async def test_evaluation_timeout(self):
        """Test evaluation timeout handling."""
        # Create an engine with a very short timeout
        engine = EvaluationEngine({'timeout': 0.1})
        
        # This sleep will cause a timeout
        with patch('asyncio.sleep', side_effect=asyncio.sleep(0.2)):
            result = await engine.evaluate("import asyncio; await asyncio.sleep(0.2); return 42")
            self.assertFalse(result.success)
            self.assertEqual(result.error['code'], -32002)

    def test_prepare_context(self):
        """Test context preparation with built-ins and numpy."""
        context = {'x': 10}
        eval_context = self.engine._prepare_context(context)
        
        # Check built-ins are available
        self.assertEqual(eval_context['abs'](-5), 5)
        self.assertEqual(eval_context['min'](1, 2, 3), 1)
        
        # Check numpy is available as 'np'
        self.assertIsNotNone(eval_context['np'])
        np.testing.assert_array_equal(
            eval_context['np'].array([1, 2, 3]),
            np.array([1, 2, 3])
        )
        
        # Check custom context is preserved
        self.assertEqual(eval_context['x'], 10)

class TestEvaluationError(unittest.TestCase):
    """Test cases for the EvaluationError exception."""

    def test_error_creation(self):
        """Test error creation with message and code."""
        error = EvaluationError("Test error", code=123, data={'key': 'value'})
        self.assertEqual(str(error), "Test error")
        self.assertEqual(error.code, 123)
        self.assertEqual(error.data, {'key': 'value'})


if __name__ == '__main__':
    unittest.main()
