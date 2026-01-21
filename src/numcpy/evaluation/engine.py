"""
MCP Evaluation Engine.

This module implements the core evaluation engine for the MCP server.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union, Tuple

import numpy as np
import asyncio
import cProfile
import pstats
import io
from ast import AST

from ..parser import parse_expression, validate_expression, evaluate_expression
from ..parser.exceptions import (
    ExpressionError,
    InvalidExpressionError,
    UnauthorizedAccessError,
    UnsupportedOperationError,
)
from .validator import validate_array_sizes, ArraySizeError
from .formatter import format_result, format_error

logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    success: bool
    result: Optional[Any] = None
    error: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

class EvaluationError(Exception):
    """Base exception for evaluation errors."""
    def __init__(self, message: str, code: int = -32603, data: Optional[Dict] = None):
        self.message = message
        self.code = code
        self.data = data or {}
        super().__init__(message)

class EvaluationEngine:
    """
    MCP Evaluation Engine.
    
    Handles the evaluation of mathematical expressions in the MCP context.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the evaluation engine.
        
        Args:
            config: Configuration dictionary for the evaluation engine.
        """
        self.config = config or {}
        self.max_array_size = self.config.get('max_array_size', 1_000_000)
        self.max_recursion_depth = self.config.get('max_recursion_depth', 10)
        self.timeout = self.config.get('timeout', 10.0)
    
    def _evaluate_sync(
        self,
        expression: str,
        context: Dict[str, Any],
        profile: bool = False
    ) -> EvaluationResult:
        """Synchronous evaluation logic to be run in a thread."""
        try:
            # Profiler setup
            profiler = None
            if profile:
                profiler = cProfile.Profile()
                profiler.enable()

            # Parse and validate the expression
            node = parse_expression(expression)
            
            # Pass allowed modules for validation
            allowed_modules = {
                'math': {k: v for k, v in __import__('math').__dict__.items() if not k.startswith('_')},
                'numpy': {k: v for k, v in np.__dict__.items() if not k.startswith('_')},
                'np': {k: v for k, v in np.__dict__.items() if not k.startswith('_')},
            }
            validate_expression(
                node, 
                allowed_modules=allowed_modules,
                allowed_names=set(context.keys())
            )
            
            # Prepare evaluation context
            eval_context = self._prepare_context(context)
            
            # Evaluate the expression
            result = evaluate_expression(node, context=eval_context)
            
            # Validate array sizes
            if isinstance(result, np.ndarray):
                validate_array_sizes(result, self.max_array_size)
            
            # Format the result
            formatted_result = format_result(result)
            
            # Collect profile stats
            profile_stats = None
            if profiler:
                profiler.disable()
                s = io.StringIO()
                ps = pstats.Stats(profiler, stream=s).sort_stats('cumulative')
                ps.print_stats(20)  # Top 20 calls
                profile_stats = s.getvalue()

            metadata = {
                'evaluated': True,
                'type': type(result).__name__,
            }
            if profile_stats:
                metadata['profile'] = profile_stats

            return EvaluationResult(
                success=True,
                result=formatted_result,
                metadata=metadata
            )
            
        except (ExpressionError, ArraySizeError, EvaluationError) as e:
            # Handle expected errors
            error_info = format_error(e)
            logger.warning(
                "Evaluation error: %s",
                error_info.get('message', 'Unknown error'),
                exc_info=True
            )
            return EvaluationResult(
                success=False,
                error=error_info,
                metadata={'evaluated': False}
            )
            
        except Exception as e:
            # Handle unexpected errors
            error_info = format_error(e, default_code=-32000)
            logger.error(
                "Unexpected evaluation error: %s",
                error_info.get('message', str(e)),
                exc_info=True
            )
            return EvaluationResult(
                success=False,
                error=error_info,
                metadata={'evaluated': False}
            )

    async def evaluate(
        self,
        expression: str,
        context: Optional[Dict[str, Any]] = None,
        profile: bool = False,
        **kwargs
    ) -> EvaluationResult:
        """
        Evaluate a mathematical expression in the MCP context.
        
        Args:
            expression: The mathematical expression to evaluate.
            context: Optional context dictionary with variables and functions.
            profile: Whether to profile the evaluation.
            **kwargs: Additional evaluation options.
            
        Returns:
            An EvaluationResult object containing the result or error information.
        """
        try:
            # Run evaluation in a separate thread with timeout
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self._evaluate_sync,
                    expression,
                    context or {},
                    profile
                ),
                timeout=self.timeout
            )
            
        except asyncio.TimeoutError:
            logger.error("Evaluation timed out after %.2fs", self.timeout)
            return EvaluationResult(
                success=False,
                error={
                    'code': -32002,
                    'message': f'Evaluation timed out after {self.timeout}s',
                    'data': {'timeout': self.timeout}
                },
                metadata={'evaluated': False, 'timeout': True}
            )
        except Exception as e:
            # This catches errors from asyncio.wait_for itself or other async issues
            logger.error("Async evaluation error: %s", str(e), exc_info=True)
            return EvaluationResult(
                success=False,
                error=format_error(e),
                metadata={'evaluated': False}
            )
    
    def _prepare_context(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare the evaluation context with required imports and utilities.
        
        Args:
            context: User-provided context.
            
        Returns:
            A dictionary containing the evaluation context.
        """
        eval_context = {
            # Add standard library functions
            'abs': abs,
            'min': min,
            'max': max,
            'sum': sum,
            'len': len,
            'round': round,
            'range': range,
            'list': list,
            'dict': dict,
            'tuple': tuple,
            'set': set,
            'str': str,
            'int': int,
            'float': float,
            'bool': bool,
            
            # Add numpy as 'np'
            'np': np,
            
            # Add math module
            'math': __import__('math'),
            
            # Add user context (takes precedence)
            **context
        }
        
        return eval_context
    
    def generate_operation_tree(
        self,
        expression: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Generate an operation tree for the given expression.
        
        This creates a structured representation of the operations that will be
        performed during evaluation.
        
        Args:
            expression: The mathematical expression to analyze.
            context: Optional context for variable resolution.
            
        Returns:
            A dictionary representing the operation tree.
        """
        try:
            node = parse_expression(expression)
            return self._build_operation_tree(node, context or {})
        except Exception as e:
            error_info = format_error(e)
            return {
                'type': 'error',
                'message': error_info.get('message', 'Failed to generate operation tree'),
                'code': error_info.get('code', -32000),
                'data': error_info.get('data', {})
            }
    
    def _build_operation_tree(
        self,
        node: AST,
        context: Dict[str, Any],
        depth: int = 0
    ) -> Dict[str, Any]:
        """Recursively build an operation tree from an AST node.
        
        Args:
            node: The AST node to process.
            context: Evaluation context for resolving names.
            depth: Current recursion depth.
            
        Returns:
            A dictionary representing the operation tree node.
        """
        if depth > self.max_recursion_depth:
            return {
                'type': 'error',
                'message': 'Maximum recursion depth exceeded',
                'code': -32001
            }
        
        node_type = node.__class__.__name__
        
        if node_type == 'BinOp':
            return {
                'type': 'binary_operation',
                'operator': node.op.__class__.__name__,
                'left': self._build_operation_tree(node.left, context, depth + 1),
                'right': self._build_operation_tree(node.right, context, depth + 1)
            }
            
        elif node_type == 'UnaryOp':
            return {
                'type': 'unary_operation',
                'operator': node.op.__class__.__name__,
                'operand': self._build_operation_tree(node.operand, context, depth + 1)
            }
            
        elif node_type == 'Call':
            func_name = None
            if hasattr(node.func, 'id'):
                func_name = node.func.id
            elif hasattr(node.func, 'attr'):
                func_name = f"{node.func.value.id}.{node.func.attr}"
                
            return {
                'type': 'function_call',
                'function': func_name or 'anonymous',
                'args': [self._build_operation_tree(arg, context, depth + 1) 
                        for arg in node.args],
                'kwargs': {kw.arg: self._build_operation_tree(kw.value, context, depth + 1)
                          for kw in node.keywords}
            }
            
        elif node_type == 'Name':
            value = context.get(node.id, f'<variable: {node.id}>')
            if callable(value):
                value = f'<function: {node.id}>'
            return {
                'type': 'variable',
                'name': node.id,
                'value': str(value) if not isinstance(value, (int, float, str, bool)) else value
            }
            
        elif node_type == 'Constant':
            return {
                'type': 'constant',
                'value': node.value,
                'kind': getattr(node, 'kind', None)
            }
            
        # Handle Python < 3.8 compatibility
        elif node_type == 'Num':
            return {'type': 'constant', 'value': node.n}
            
        elif node_type == 'Str':
            return {'type': 'constant', 'value': node.s}
            
        elif node_type == 'List':
            return {
                'type': 'list',
                'elements': [self._build_operation_tree(elt, context, depth + 1)
                            for elt in node.elts]
            }
            
        elif node_type == 'Dict':
            return {
                'type': 'dict',
                'keys': [self._build_operation_tree(k, context, depth + 1)
                         for k in node.keys],
                'values': [self._build_operation_tree(v, context, depth + 1)
                           for v in node.values]
            }
            
        return {
            'type': 'unknown',
            'node_type': node_type,
            'description': str(node)
        }
