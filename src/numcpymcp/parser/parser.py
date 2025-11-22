"""
AST Parser and Validator for MCP expressions.

This module provides functionality to parse mathematical expressions into ASTs,
validate them against a whitelist of allowed operations, and evaluate them safely.
"""

import ast
import operator
import math
from typing import Any, Dict, List, Optional, Set, Union, Tuple

import numpy as np
from .exceptions import (
    ExpressionError,
    InvalidExpressionError,
    UnsupportedOperationError,
    UnauthorizedAccessError,
    FunctionCallError,
    ValidationError,
    NameNotDefinedError,
)

# Type aliases
Node = ast.AST
Context = Dict[str, Any]

# Whitelist of allowed built-in functions and constants
SAFE_BUILTINS = {
    'abs': abs,
    'max': max,
    'min': min,
    'round': round,
    'sum': sum,
    'len': len,
}

# Whitelist of allowed math module functions and constants
SAFE_MATH = {
    # Constants
    'pi': math.pi,
    'e': math.e,
    'inf': math.inf,
    'nan': math.nan,
    
    # Number-theoretic and representation functions
    'ceil': math.ceil,
    'floor': math.floor,
    'gcd': math.gcd,
    'isfinite': math.isfinite,
    'isinf': math.isinf,
    'isnan': math.isnan,
    'trunc': math.trunc,
    
    # Power and logarithmic functions
    'exp': math.exp,
    'expm1': math.expm1,
    'log': math.log,
    'log1p': math.log1p,
    'log2': math.log2,
    'log10': math.log10,
    'pow': math.pow,
    'sqrt': math.sqrt,
    
    # Trigonometric functions
    'acos': math.acos,
    'asin': math.asin,
    'atan': math.atan,
    'atan2': math.atan2,
    'cos': math.cos,
    'hypot': math.hypot,
    'sin': math.sin,
    'tan': math.tan,
    'degrees': math.degrees,
    'radians': math.radians,
}

# Whitelist of allowed NumPy functions
SAFE_NUMPY = {
    # Array creation
    'array': np.array,
    'arange': np.arange,
    'linspace': np.linspace,
    'zeros': np.zeros,
    'ones': np.ones,
    'full': np.full,
    'identity': np.identity,
    'eye': np.eye,
    
    # Array manipulation
    'reshape': np.reshape,
    'flatten': np.ndarray.flatten,
    'transpose': np.transpose,
    'concatenate': np.concatenate,
    'stack': np.stack,
    'hstack': np.hstack,
    'vstack': np.vstack,
    
    # Mathematical functions
    'add': np.add,
    'subtract': np.subtract,
    'multiply': np.multiply,
    'divide': np.divide,
    'power': np.power,
    'sqrt': np.sqrt,
    'square': np.square,
    'abs': np.abs,
    'exp': np.exp,
    'log': np.log,
    'log10': np.log10,
    'log2': np.log2,
    'sin': np.sin,
    'cos': np.cos,
    'tan': np.tan,
    'arcsin': np.arcsin,
    'arccos': np.arccos,
    'arctan': np.arctan,
    'sinh': np.sinh,
    'cosh': np.cosh,
    'tanh': np.tanh,
    'arcsinh': np.arcsinh,
    'arccosh': np.arccosh,
    'arctanh': np.arctanh,
    'deg2rad': np.deg2rad,
    'rad2deg': np.rad2deg,
    
    # Statistical functions
    'mean': np.mean,
    'median': np.median,
    'std': np.std,
    'var': np.var,
    'min': np.min,
    'max': np.max,
    'sum': np.sum,
    'prod': np.prod,
    'cumsum': np.cumsum,
    'cumprod': np.cumprod,
    'percentile': np.percentile,
    'ptp': np.ptp,
    
    # Logical functions
    'all': np.all,
    'any': np.any,
    'logical_and': np.logical_and,
    'logical_or': np.logical_or,
    'logical_not': np.logical_not,
    'logical_xor': np.logical_xor,
    
    # Comparison functions
    'equal': np.equal,
    'not_equal': np.not_equal,
    'greater': np.greater,
    'greater_equal': np.greater_equal,
    'less': np.less,
    'less_equal': np.less_equal,
}

# Supported binary operations
BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

# Supported unary operations
UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Supported comparison operations
COMPARISON_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: lambda a, b: a is b,
    ast.IsNot: lambda a, b: a is not b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

# Supported boolean operations
BOOL_OPS = {
    ast.And: lambda *args: all(args),
    ast.Or: lambda *args: any(args),
}

class ExpressionValidator(ast.NodeVisitor):
    """AST validator that checks for allowed nodes and operations."""
    
    def __init__(self, allowed_modules: Optional[Dict[str, Dict[str, Any]]] = None):
        """Initialize the validator.
        
        Args:
            allowed_modules: Dictionary of allowed modules and their allowed members.
                Format: {'module_name': {'function1': func1, 'constant1': value1, ...}}
        """
        self.allowed_modules = allowed_modules or {}
        self.allowed_names = set(SAFE_BUILTINS.keys())
        
        # Add allowed module names and their members
        for module_name, members in self.allowed_modules.items():
            self.allowed_names.add(module_name)
            self.allowed_names.update(members.keys())
    
    def visit(self, node: Node) -> Any:
        """Visit a node and validate it."""
        method = 'visit_' + node.__class__.__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node)
    
    def generic_visit(self, node: Node) -> None:
        """Called if no explicit visitor function exists for a node."""
        # By default, disallow all nodes unless explicitly allowed
        raise UnsupportedOperationError(
            f"Operation '{node.__class__.__name__}' is not supported",
            node=node
        )
    
    # Allowed node types
    def visit_Module(self, node: ast.Module) -> None:
        for stmt in node.body:
            self.visit(stmt)
    
    def visit_Expression(self, node: ast.Expression) -> None:
        """Handle Expression nodes from ast.parse(mode='eval')."""
        self.visit(node.body)
    
    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)
    
    def visit_Constant(self, node: ast.Constant) -> None:
        pass  # All constants are allowed
    
    def visit_Num(self, node: ast.Num) -> None:
        pass  # For Python < 3.8 compatibility
    
    def visit_Str(self, node: ast.Str) -> None:
        pass  # String literals are allowed
    
    def visit_Bytes(self, node: ast.Bytes) -> None:
        pass  # Bytes literals are allowed
    
    def visit_List(self, node: ast.List) -> None:
        for elt in node.elts:
            self.visit(elt)
    
    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            self.visit(elt)
    
    def visit_Dict(self, node: ast.Dict) -> None:
        for key in node.keys:
            self.visit(key)
        for value in node.values:
            self.visit(value)
    
    def visit_Name(self, node: ast.Name) -> None:
        # Allow all names - the evaluator will check if they're defined
        # This allows user-provided variables while still restricting
        # function calls and attribute access
        pass
    
    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Only allow attribute access on modules that are in the allowed list
        if isinstance(node.value, ast.Name):
            module_name = node.value.id
            if module_name in self.allowed_modules:
                if node.attr in self.allowed_modules[module_name]:
                    return  # Allowed module attribute access
        
        # If we get here, the attribute access is not allowed
        raise UnauthorizedAccessError(
            f"Access to attribute '{node.attr}' is not allowed",
            node=node
        )
    
    # Allowed operations
    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if not isinstance(node.op, tuple(UNARY_OPS.keys())):
            raise UnsupportedOperationError(
                f"Unary operation '{node.op.__class__.__name__}' is not supported",
                node=node
            )
        self.visit(node.operand)
    
    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not isinstance(node.op, tuple(BINARY_OPS.keys())):
            raise UnsupportedOperationError(
                f"Binary operation '{node.op.__class__.__name__}' is not supported",
                node=node
            )
        self.visit(node.left)
        self.visit(node.right)
    
    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if not isinstance(node.op, tuple(BOOL_OPS.keys())):
            raise UnsupportedOperationError(
                f"Boolean operation '{node.op.__class__.__name__}' is not supported",
                node=node
            )
        for value in node.values:
            self.visit(value)
    
    def visit_Compare(self, node: ast.Compare) -> None:
        self.visit(node.left)
        for op in node.ops:
            if not isinstance(op, tuple(COMPARISON_OPS.keys())):
                raise UnsupportedOperationError(
                    f"Comparison operation '{op.__class__.__name__}' is not supported",
                    node=node
                )
        for comparator in node.comparators:
            self.visit(comparator)
    
    def visit_Call(self, node: ast.Call) -> None:
        # Check if this is a function call to an allowed function
        if isinstance(node.func, ast.Name):
            if node.func.id not in self.allowed_names:
                raise UnauthorizedAccessError(
                    f"Function '{node.func.id}' is not allowed",
                    node=node
                )
        elif isinstance(node.func, ast.Attribute):
            # Handle method calls on allowed modules
            self.visit_Attribute(node.func)
        else:
            raise UnsupportedOperationError(
                f"Function call type '{node.func.__class__.__name__}' is not supported",
                node=node
            )
        
        # Check arguments
        for arg in node.args:
            self.visit(arg)
        for kw in node.keywords:
            self.visit(kw.value)
    
    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)
        self.visit(node.slice)
    
    def visit_Index(self, node: ast.Index) -> None:
        self.visit(node.value)
    
    def visit_Slice(self, node: ast.Slice) -> None:
        if node.lower is not None:
            self.visit(node.lower)
        if node.upper is not None:
            self.visit(node.upper)
        if node.step is not None:
            self.visit(node.step)


class ExpressionEvaluator(ast.NodeVisitor):
    """AST evaluator that safely evaluates validated expressions."""
    
    def __init__(self, context: Optional[Dict[str, Any]] = None):
        """Initialize the evaluator with a context dictionary."""
        self.context = context or {}
        self.allowed_modules = {
            'math': SAFE_MATH,
            'numpy': SAFE_NUMPY,
            'np': SAFE_NUMPY,  # Alias for numpy
        }
        
        # Add built-ins to context
        self.context.update(SAFE_BUILTINS)
        
        # Add allowed modules to context
        for module_name, members in self.allowed_modules.items():
            self.context[module_name] = {k: v for k, v in members.items()}
    
    def evaluate(self, node: Node) -> Any:
        """Evaluate an AST node."""
        return self.visit(node)
    
    def visit(self, node: Node) -> Any:
        """Visit a node and evaluate it."""
        method = 'visit_' + node.__class__.__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node)
    
    def generic_visit(self, node: Node) -> None:
        """Called if no explicit visitor function exists for a node."""
        raise UnsupportedOperationError(
            f"Operation '{node.__class__.__name__}' is not supported for evaluation",
            node=node
        )
    
    # Node visitors
    def visit_Module(self, node: ast.Module) -> Any:
        if len(node.body) != 1:
            raise ValidationError("Only single expressions are supported")
        return self.visit(node.body[0])
    
    def visit_Expression(self, node: ast.Expression) -> Any:
        """Handle Expression nodes from ast.parse(mode='eval')."""
        return self.visit(node.body)
    
    def visit_Expr(self, node: ast.Expr) -> Any:
        return self.visit(node.value)
    
    def visit_Constant(self, node: ast.Constant) -> Any:
        return node.value
    
    def visit_Num(self, node: ast.Num) -> Any:  # Python < 3.8 compatibility
        return node.n
    
    def visit_Str(self, node: ast.Str) -> str:  # Python < 3.8 compatibility
        return node.s
    
    def visit_Bytes(self, node: ast.Bytes) -> bytes:  # Python < 3.8 compatibility
        return node.s
    
    def visit_List(self, node: ast.List) -> list:
        return [self.visit(elt) for elt in node.elts]
    
    def visit_Tuple(self, node: ast.Tuple) -> tuple:
        return tuple(self.visit(elt) for elt in node.elts)
    
    def visit_Dict(self, node: ast.Dict) -> dict:
        keys = [self.visit(key) for key in node.keys]
        values = [self.visit(value) for value in node.values]
        return dict(zip(keys, values))
    
    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in self.context:
            return self.context[node.id]
        raise NameNotDefinedError(node.id, node=node)
    
    def visit_Attribute(self, node: ast.Attribute) -> Any:
        value = self.visit(node.value)
        if isinstance(value, dict) and node.attr in value:
            return value[node.attr]
        return getattr(value, node.attr)
    
    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self.visit(node.operand)
        op = UNARY_OPS.get(type(node.op))
        if op is None:
            raise UnsupportedOperationError(
                f"Unary operation '{node.op.__class__.__name__}' is not supported",
                node=node
            )
        return op(operand)
    
    def visit_BinOp(self, node: ast.BinOp) -> Any:
        left = self.visit(node.left)
        right = self.visit(node.right)
        op = BINARY_OPS.get(type(node.op))
        if op is None:
            raise UnsupportedOperationError(
                f"Binary operation '{node.op.__class__.__name__}' is not supported",
                node=node
            )
        return op(left, right)
    
    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        op = BOOL_OPS.get(type(node.op))
        if op is None:
            raise UnsupportedOperationError(
                f"Boolean operation '{node.op.__class__.__name__}' is not supported",
                node=node
            )
        values = [self.visit(value) for value in node.values]
        return op(*values)
    
    def visit_Compare(self, node: ast.Compare) -> Any:
        left = self.visit(node.left)
        result = True
        
        for op, comparator in zip(node.ops, node.comparators):
            right = self.visit(comparator)
            op_func = COMPARISON_OPS.get(type(op))
            if op_func is None:
                raise UnsupportedOperationError(
                    f"Comparison operation '{op.__class__.__name__}' is not supported",
                    node=node
                )
            
            if not op_func(left, right):
                result = False
                break
            
            left = right
        
        return result
    
    def visit_Call(self, node: ast.Call) -> Any:
        # Get the function to call
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in self.context:
                func = self.context[func_name]
            else:
                raise NameNotDefinedError(func_name, node=node.func)
        elif isinstance(node.func, ast.Attribute):
            # Handle method calls on modules
            value = self.visit(node.func.value)
            func_name = node.func.attr
            
            # Check if this is a module with allowed functions
            if isinstance(value, dict):
                if func_name in value:
                    func = value[func_name]
                else:
                    raise NameNotDefinedError(
                        f"No attribute '{func_name}' in module",
                        node=node.func
                    )
            else:
                # It's a regular method call
                func = getattr(value, func_name, None)
                if func is None:
                    raise NameNotDefinedError(
                        f"No attribute '{func_name}' on {type(value).__name__}",
                        node=node.func
                    )
        else:
            raise UnsupportedOperationError(
                f"Function call type '{node.func.__class__.__name__}' is not supported",
                node=node
            )
        
        # Prepare arguments
        args = [self.visit(arg) for arg in node.args]
        kwargs = {kw.arg: self.visit(kw.value) for kw in node.keywords}
        
        # Call the function
        try:
            return func(*args, **kwargs)
        except Exception as e:
            raise FunctionCallError(
                func_name=func_name,
                message=str(e),
                node=node
            )
    
    def visit_Subscript(self, node: ast.Subscript) -> Any:
        value = self.visit(node.value)
        index = self.visit(node.slice)
        
        if isinstance(index, tuple):  # For Python 3.8+ compatibility
            return value[index[0]]
        return value[index]
    
    def visit_Index(self, node: ast.Index) -> Any:
        return self.visit(node.value)
    
    def visit_Slice(self, node: ast.Slice) -> slice:
        lower = self.visit(node.lower) if node.lower is not None else None
        upper = self.visit(node.upper) if node.upper is not None else None
        step = self.visit(node.step) if node.step is not None else None
        return slice(lower, upper, step)


def parse_expression(expr: str) -> ast.AST:
    """Parse a mathematical expression into an AST.
    
    Args:
        expr: The expression string to parse.
        
    Returns:
        The parsed AST.
        
    Raises:
        InvalidExpressionError: If the expression is not valid Python syntax.
    """
    try:
        return ast.parse(expr, mode='eval')
    except SyntaxError as e:
        raise InvalidExpressionError(
            f"Invalid expression: {e.msg}",
            node=None
        )


def validate_expression(node: ast.AST, allowed_modules: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
    """Validate that an AST only contains allowed nodes and operations.
    
    Args:
        node: The AST to validate.
        allowed_modules: Dictionary of allowed modules and their allowed members.
            Format: {'module_name': {'function1': func1, 'constant1': value1, ...}}
            
    Raises:
        UnsupportedOperationError: If an unsupported operation is found.
        UnauthorizedAccessError: If an unauthorized name or attribute is accessed.
    """
    validator = ExpressionValidator(allowed_modules=allowed_modules)
    validator.visit(node)


def evaluate_expression(
    expr: Union[str, ast.AST], 
    context: Optional[Dict[str, Any]] = None,
    allowed_modules: Optional[Dict[str, Dict[str, Any]]] = None
) -> Any:
    """Safely evaluate a mathematical expression.
    
    Args:
        expr: The expression to evaluate, either as a string or an AST.
        context: Optional dictionary of variables to make available to the expression.
        allowed_modules: Optional dictionary of allowed modules and their members.
            Format: {'module_name': {'function1': func1, 'constant1': value1, ...}}
            
    Returns:
        The result of evaluating the expression.
        
    Raises:
        InvalidExpressionError: If the expression is not valid Python syntax.
        UnsupportedOperationError: If an unsupported operation is found.
        UnauthorizedAccessError: If an unauthorized name or attribute is accessed.
        FunctionCallError: If a function call fails.
        ValidationError: If the expression is not a valid mathematical expression.
    """
    # Parse the expression if it's a string
    if isinstance(expr, str):
        node = parse_expression(expr)
    else:
        node = expr
    
    # Set up allowed modules with safe defaults if not provided
    if allowed_modules is None:
        allowed_modules = {
            'math': SAFE_MATH,
            'numpy': SAFE_NUMPY,
            'np': SAFE_NUMPY,  # Alias for numpy
        }
    
    # Validate the expression
    validate_expression(node, allowed_modules=allowed_modules)
    
    # Evaluate the expression
    evaluator = ExpressionEvaluator(context=context)
    return evaluator.visit(node)
