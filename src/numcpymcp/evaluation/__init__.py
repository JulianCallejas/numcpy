"""
MCP Evaluation Engine.

This module provides the core evaluation engine for the MCP server, handling the
processing of mathematical expressions and generation of MCP-compliant responses.
"""

from .engine import EvaluationEngine, EvaluationResult, EvaluationError
from .formatter import format_result, format_error
from .validator import validate_array_sizes, ArraySizeError

__all__ = [
    'EvaluationEngine',
    'EvaluationResult',
    'EvaluationError',
    'format_result',
    'format_error',
    'validate_array_sizes',
    'ArraySizeError',
]
