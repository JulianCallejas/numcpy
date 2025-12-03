"""
AST Parser and Validator for MCP expressions.

This module provides functionality to parse mathematical expressions into ASTs,
validate them against a whitelist of allowed operations, and evaluate them safely.
"""

import ast
import operator
import math
from typing import Any, Dict, List, Optional, Set, Tuple, Union, Callable, Iterator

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
    'range': range,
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
    ast.Not: operator.not_,  # Add support for boolean 'not' operation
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

def get_names(node: ast.AST) -> Set[str]:
    """Extract all names from an AST node."""
    names = set()
    
    class NameCollector(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            names.add(node.id)
    
    NameCollector().visit(node)
    return names


class ExpressionValidator(ast.NodeVisitor):
    """AST validator that checks for allowed nodes and operations."""
    
    def __init__(
        self, 
        allowed_modules: Optional[Dict[str, Dict[str, Any]]] = None, 
        allowed_names: Optional[Set[str]] = None,
        max_call_depth: int = 10,
        max_args: int = 10,
        max_expression_length: int = 10000
    ):
        """Initialize the validator.
        
        Args:
            allowed_modules: Dictionary of allowed modules and their allowed members.
                Format: {'module_name': {'function1': func1, 'constant1': value1, ...}}
            allowed_names: Set of additional allowed names (e.g. from context).
            max_call_depth: Maximum allowed depth of nested function calls.
            max_args: Maximum number of arguments allowed in a function call.
            max_expression_length: Maximum length of the expression string.
        """
        self.allowed_modules = allowed_modules or {}
        self.allowed_names = set(SAFE_BUILTINS.keys())
        self.max_call_depth = max_call_depth
        self.max_args = max_args
        self.max_expression_length = max_expression_length
        self.call_depth = 0
        
        if allowed_names:
            self.allowed_names.update(allowed_names)
        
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
        # First, visit the value being accessed to ensure it's allowed
        self.visit(node.value)
        
        # Special case: Allow .tolist() on numpy arrays and their results
        if node.attr == 'tolist':
            # If the value is a name that might be a numpy array
            if isinstance(node.value, ast.Name) and node.value.id in self.allowed_modules.get('numpy', {}):
                return  # Allow tolist() on numpy modules
                
            # If the value is a numpy array constructor
            if isinstance(node.value, ast.Call) and \
               isinstance(node.value.func, ast.Attribute) and \
               isinstance(node.value.func.value, ast.Name) and \
               node.value.func.value.id in ('np', 'numpy'):
                return  # Allow tolist() on numpy array constructors
            
            # If the value is a numpy function call that returns an array
            if isinstance(node.value, ast.Call) and \
               isinstance(node.value.func, ast.Name) and \
               node.value.func.id in self.allowed_modules.get('numpy', {}):
                return  # Allow tolist() on numpy function results
                
            # If the value is an attribute access on a numpy array
            if isinstance(node.value, ast.Attribute) and \
               isinstance(node.value.value, ast.Name) and \
               node.value.value.id in ('np', 'numpy'):
                return  # Allow tolist() on numpy attributes
                
        # Check if the attribute access is on a module
        if isinstance(node.value, ast.Name) and node.value.id in self.allowed_modules:
            # Check if the attribute is in the allowed members of the module
            if node.attr not in self.allowed_modules.get(node.value.id, {}):
                raise UnauthorizedAccessError(
                    f"Access to '{node.attr}' from module '{node.value.id}' is not allowed",
                    node=node
                )
        # Check if the base object is in allowed names
        elif isinstance(node.value, ast.Name) and node.value.id not in self.allowed_names:
            raise UnauthorizedAccessError(
                f"Name '{node.value.id}' is not defined or not allowed",
                node=node
            )
        # For other cases, ensure the attribute access is valid
        elif not hasattr(ast, node.attr) and not node.attr.startswith('__'):
            # This is a potentially dangerous attribute access
            raise UnauthorizedAccessError(
                f"Access to attribute '{node.attr}' is not allowed",
                node=node
            )
    
    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Raise UnsupportedOperationError for lambda expressions."""
        raise UnsupportedOperationError("lambda expressions are not supported", node=node)
    
    def visit_ListComp(self, node: ast.ListComp) -> None:
        """Raise UnsupportedOperationError for list comprehensions."""
        raise UnsupportedOperationError("list comprehensions are not supported", node=node)
    
    def visit_DictComp(self, node: ast.DictComp) -> None:
        """Raise UnsupportedOperationError for dict comprehensions."""
        raise UnsupportedOperationError("dictionary comprehensions are not supported", node=node)
    
    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        """Raise UnsupportedOperationError for generator expressions."""
        raise UnsupportedOperationError("generator expressions are not supported", node=node)
    
    def visit_Yield(self, node: ast.Yield) -> None:
        """Raise UnsupportedOperationError for yield expressions."""
        raise UnsupportedOperationError("yield expressions are not supported", node=node)
    
    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        """Raise UnsupportedOperationError for yield from expressions."""
        raise UnsupportedOperationError("yield from expressions are not supported", node=node)
    
    def visit_Await(self, node: ast.Await) -> None:
        """Raise UnsupportedOperationError for await expressions."""
        raise UnsupportedOperationError("await expressions are not supported", node=node)
    
    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        """Raise UnsupportedOperationError for async for loops."""
        raise UnsupportedOperationError("async for loops are not supported", node=node)
    
    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        """Raise UnsupportedOperationError for async with statements."""
        raise UnsupportedOperationError("async with statements are not supported", node=node)
    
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
    
    def __init__(self, context: Optional[Dict[str, Any]] = None, max_call_depth: int = 100, max_args: int = 20):
        """Initialize the evaluator with a context dictionary.
        
        Args:
            context: Dictionary of variables and functions available in the evaluation context.
            max_call_depth: Maximum depth of nested function calls allowed.
            max_args: Maximum number of arguments allowed in a function call.
        """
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
            
        # Initialize call tracking
        self.call_depth = 0
        self.max_call_depth = max_call_depth
        self.max_args = max_args
    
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
        # Check call depth
        self.call_depth += 1
        if self.call_depth > self.max_call_depth:
            raise UnsupportedOperationError(
                f"Maximum call depth of {self.max_call_depth} exceeded"
            )
            
        # Check number of arguments
        if len(node.args) + len(node.keywords) > self.max_args:
            raise UnsupportedOperationError(
                f"Maximum number of arguments ({self.max_args}) exceeded"
            )
        
        # Check function name and get function info if available
        func_info = None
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
        UnsupportedOperationError: If the expression contains unsupported operations.
    """
    if not expr or not expr.strip():
        raise InvalidExpressionError("Empty expression")
        
    # Check for disallowed statements
    disallowed_keywords = [
        'import', 'from', 'def', 'class', 'lambda', 'yield', 'return',
        'global', 'nonlocal', 'del', 'with', 'async', 'await', ':=',
        'try', 'except', 'finally', 'raise', 'assert', 'while', 'for',
        'if', 'else', 'elif', 'pass', 'break', 'continue', 'as'
    ]
    
    # Check for assignment (but not ==, !=, >=, <=, <>)
    # Also, we need to be careful with keyword arguments in function calls
    in_string = False
    in_func_call = 0
    in_brackets = 0
    
    i = 0
    while i < len(expr):
        char = expr[i]
        
        # Handle string literals
        if char in ('"', "'"):
            if not in_string:
                in_string = char
            elif in_string == char:
                in_string = False
        # Skip escaped quotes in strings
        elif in_string and char == '\\':
            i += 1  # Skip the next character
            
        # Track function calls and brackets
        elif not in_string:
            if char == '(':
                in_func_call += 1
            elif char == ')':
                in_func_call = max(0, in_func_call - 1)
            elif char == '[':
                in_brackets += 1
            elif char == ']':
                in_brackets = max(0, in_brackets - 1)
            
            # Check for assignment outside of function calls and brackets
            elif char == '=' and in_func_call == 0 and in_brackets == 0:
                # Check if it's part of a comparison operator
                if i > 0 and expr[i-1] in ('!', '<', '>', '='):
                    pass  # It's part of a comparison operator
                elif i < len(expr) - 1 and expr[i+1] == '=':
                    i += 1  # Skip the next '='
                else:
                    raise UnsupportedOperationError("Assignment operations are not supported")
        i += 1
    
    # Check for disallowed keywords (but not as part of other words)
    for keyword in disallowed_keywords:
        # Use regex to match whole words only
        import re
        if re.search(rf'(^|\W){keyword}(\W|$)', expr):
            raise UnsupportedOperationError(f"'{keyword}' statements are not supported in expressions")
    
    try:
        tree = ast.parse(expr, mode='eval')
        
        # Additional validation for the parsed AST
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, 
                              ast.ClassDef, ast.AsyncFunctionDef, ast.AsyncFor, 
                              ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom)):
                raise UnsupportedOperationError(
                    f"Unsupported operation: {type(node).__name__} is not allowed in expressions"
                )
                
        return tree
        
    except SyntaxError as e:
        # Provide more helpful error messages for common issues
        if "unexpected EOF" in str(e):
            raise InvalidExpressionError("Incomplete expression")
        elif "invalid syntax" in str(e):
            raise InvalidExpressionError(f"Invalid syntax: {str(e).split('(')[0]}")
        else:
            raise InvalidExpressionError(f"Invalid expression: {str(e)}")


def validate_expression(
    node: ast.AST, 
    allowed_modules: Optional[Dict[str, Dict[str, Any]]] = None,
    allowed_names: Optional[Union[Set[str], Dict[str, Any]]] = None
) -> None:
    """Validate that an AST only contains allowed nodes and operations.
    
    Args:
        node: The AST to validate.
        allowed_modules: Dictionary of allowed modules and their allowed members.
            Format: {'module_name': {'function1': func1, 'constant1': value1, ...}}
        allowed_names: Set or dict of additional allowed names (e.g. from context).
            If a dict is provided, its keys will be used as the set of allowed names.
            
    Raises:
        UnsupportedOperationError: If an unsupported operation is found.
        UnauthorizedAccessError: If an unauthorized name or attribute is accessed.
        ValidationError: If the AST fails validation for other reasons.
    """
    if not isinstance(node, ast.AST):
        raise ValidationError(f"Expected AST node, got {type(node).__name__}")
    
    # Convert allowed_names to a set if it's a dict
    names_set = None
    if allowed_names is not None:
        names_set = set(allowed_names.keys() if isinstance(allowed_names, dict) else allowed_names)
    
    validator = ExpressionValidator(
        allowed_modules=allowed_modules, 
        allowed_names=names_set or set()
    )
    
    try:
        validator.visit(node)
    except Exception as e:
        # Re-raise our custom exceptions as-is
        if isinstance(e, (UnsupportedOperationError, UnauthorizedAccessError, ValidationError)):
            raise
            
        # Convert other exceptions to ValidationError with more context
        raise ValidationError(f"Validation failed: {str(e)}") from e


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
        TypeError: If there's a type error during evaluation.
    """
    # If input is a string, parse it first
    if isinstance(expr, str):
        try:
            node = parse_expression(expr)
        except (SyntaxError, InvalidExpressionError) as e:
            raise InvalidExpressionError(f"Invalid expression: {str(e)}")
    else:
        node = expr
    
    # Prepare context and allowed names
    context = context or {}
    
    # Default allowed modules if none provided
    if allowed_modules is None:
        allowed_modules = {
            'math': SAFE_MATH,
            'numpy': SAFE_NUMPY,
            'np': SAFE_NUMPY  # Alias for numpy
        }
    
    # Add allowed module names to the context if they're not already there
    for mod_name, mod_members in allowed_modules.items():
        if mod_name not in context:
            context[mod_name] = mod_members
    
    # Get all allowed names (context keys + module names)
    allowed_names = set(context.keys())
    
    # Validate the expression
    try:
        validate_expression(
            node, 
            allowed_modules=allowed_modules, 
            allowed_names=allowed_names
        )
    except (UnsupportedOperationError, UnauthorizedAccessError, ValidationError) as e:
        raise  # Re-raise these as-is
    except Exception as e:
        raise ValidationError(f"Validation failed: {str(e)}") from e
    
    # Evaluate the expression with better error handling
    try:
        # Initialize the evaluator with the full context
        evaluator = ExpressionEvaluator(context=context)
        
        # Ensure all names in the expression are in the context or are allowed modules
        for name in get_names(node):
            if name not in context and name not in allowed_modules:
                raise NameNotDefinedError(name)
        
        result = evaluator.evaluate(node)
        
        # Special handling for numpy arrays to ensure they can be properly compared in tests
        if hasattr(result, 'tolist'):
            return result.tolist()
            
        return result
        
    except TypeError as e:
        # Handle type errors with more descriptive messages
        error_msg = str(e)
        if "unsupported operand type(s)" in error_msg:
            # Extract the operation and types from the error message
            parts = error_msg.split(":")
            if len(parts) > 1:
                op = parts[0].strip()
                types = parts[1].strip()
                raise TypeError(f"Operation {op} not supported between {types}")
        elif "can only concatenate" in error_msg:
            # Handle string concatenation errors
            raise TypeError("Can only concatenate str (not int) to str")
        raise TypeError(f"Type error: {error_msg}")
        
    except ValueError as e:
        # Handle value errors
        raise FunctionCallError("builtin", f"Value error: {str(e)}")
        
    except AttributeError as e:
        # Handle attribute errors
        raise FunctionCallError("builtin", f"Attribute error: {str(e)}")
        
    except NameError as e:
        # Handle undefined names
        name = str(e).split("'")[1] if "'" in str(e) else "unknown"
        raise NameNotDefinedError(name)
        
    except ZeroDivisionError as e:
        # Handle division by zero
        raise FunctionCallError("division", "division by zero")
        
    except IndexError as e:
        # Handle index out of range
        raise FunctionCallError("indexing", "list index out of range")
        
    except Exception as e:
        # Catch-all for any other exceptions
        raise FunctionCallError("evaluation", f"Error: {str(e)}")
