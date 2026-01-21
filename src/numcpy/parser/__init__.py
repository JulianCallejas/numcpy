"""
AST Parser and Validator for MCP expressions.

This module provides functionality to parse mathematical expressions into ASTs,
validate them against a whitelist of allowed operations, and evaluate them safely.
"""

from .parser import parse_expression, validate_expression, evaluate_expression
from .exceptions import (
    ExpressionError,
    InvalidExpressionError,
    UnsupportedOperationError,
    UnauthorizedAccessError,
    FunctionCallError,
)

__all__ = [
    'parse_expression',
    'validate_expression',
    'evaluate_expression',
    'ExpressionError',
    'FunctionCallError',
    'InvalidExpressionError',
    'UnsupportedOperationError',
    'UnauthorizedAccessError',
]
