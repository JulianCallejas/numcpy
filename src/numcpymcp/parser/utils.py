"""
Utility functions for the MCP expression parser.
"""

import ast
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .exceptions import (
    ExpressionError,
    InvalidExpressionError,
    UnsupportedOperationError,
    UnauthorizedAccessError,
)

def get_expression_variables(node: ast.AST) -> Set[str]:
    """Extract all variable names used in an expression.
    
    Args:
        node: The AST node to analyze.
        
    Returns:
        A set of variable names used in the expression.
    """
    class VariableVisitor(ast.NodeVisitor):
        def __init__(self):
            self.variables = set()
            
        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load):
                self.variables.add(node.id)
            self.generic_visit(node)
    
    visitor = VariableVisitor()
    visitor.visit(node)
    return visitor.variables


def validate_variable_names(node: ast.AST, allowed_vars: Optional[Set[str]] = None) -> None:
    """Validate that only allowed variable names are used in an expression.
    
    Args:
        node: The AST node to validate.
        allowed_vars: Set of allowed variable names. If None, all names are allowed.
        
    Raises:
        UnauthorizedAccessError: If an unauthorized variable name is used.
    """
    if allowed_vars is None:
        return
    
    class NameValidator(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load) and node.id not in allowed_vars:
                raise UnauthorizedAccessError(
                    f"Use of variable '{node.id}' is not allowed",
                    node=node
                )
            self.generic_visit(node)
    
    NameValidator().visit(node)


def substitute_variables(
    node: ast.AST, 
    substitutions: Dict[str, Any],
    inplace: bool = False
) -> ast.AST:
    """Substitute variable names in an AST with their values.
    
    Args:
        node: The AST node to process.
        substitutions: Dictionary mapping variable names to their values.
        inplace: If True, modify the input AST in place. Otherwise, return a copy.
        
    Returns:
        The AST with variables substituted with their values.
    """
    if not inplace:
        node = ast.fix_missing_locations(ast.copy_location(ast.parse('0'), node))
    
    class SubstitutionTransformer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in substitutions and isinstance(node.ctx, ast.Load):
                value = substitutions[node.id]
                if isinstance(value, (int, float, str, bytes, bool, type(None))):
                    return ast.Constant(value=value, kind=None)
                elif isinstance(value, (list, tuple)):
                    elts = [ast.Constant(v, kind=None) for v in value]
                    return ast.List(elts=elts, ctx=ast.Load())
                elif isinstance(value, dict):
                    keys = [ast.Constant(k, kind=None) for k in value.keys()]
                    values = [ast.Constant(v, kind=None) for v in value.values()]
                    return ast.Dict(keys=keys, values=values)
            return node
    
    return SubstitutionTransformer().visit(node)


def get_expression_operations(node: ast.AST) -> Set[str]:
    """Get a set of all operations used in an expression.
    
    Args:
        node: The AST node to analyze.
        
    Returns:
        A set of operation names used in the expression.
    """
    class OperationVisitor(ast.NodeVisitor):
        def __init__(self):
            self.operations = set()
            
        def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
            self.operations.add(f"unary_{node.op.__class__.__name__}")
            self.generic_visit(node)
            
        def visit_BinOp(self, node: ast.BinOp) -> None:
            self.operations.add(f"binary_{node.op.__class__.__name__}")
            self.generic_visit(node)
            
        def visit_BoolOp(self, node: ast.BoolOp) -> None:
            self.operations.add(f"bool_{node.op.__class__.__name__}")
            self.generic_visit(node)
            
        def visit_Compare(self, node: ast.Compare) -> None:
            for op in node.ops:
                self.operations.add(f"compare_{op.__class__.__name__}")
            self.generic_visit(node)
            
        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name):
                self.operations.add(f"call_{node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                self.operations.add(f"call_{node.func.attr}")
            self.generic_visit(node)
    
    visitor = OperationVisitor()
    visitor.visit(node)
    return visitor.operations


def check_expression_complexity(node: ast.AST, max_depth: int = 10) -> None:
    """Check if an expression exceeds the maximum allowed complexity.
    
    Args:
        node: The AST node to check.
        max_depth: Maximum allowed depth of the AST.
        
    Raises:
        ValidationError: If the expression is too complex.
    """
    class DepthChecker(ast.NodeVisitor):
        def __init__(self, max_depth: int):
            self.max_depth = max_depth
            self.depth = 0
            
        def generic_visit(self, node: ast.AST) -> None:
            self.depth += 1
            if self.depth > self.max_depth:
                raise ValidationError(
                    f"Expression is too complex (max depth: {self.max_depth})",
                    node=node
                )
            super().generic_visit(node)
            self.depth -= 1
    
    DepthChecker(max_depth).visit(node)


def ast_to_string(node: ast.AST) -> str:
    """Convert an AST node back to a string representation.
    
    This is useful for debugging and error messages.
    
    Args:
        node: The AST node to convert.
        
    Returns:
        A string representation of the AST node.
    """
    if isinstance(node, ast.Module):
        return '\n'.join(ast_to_string(stmt) for stmt in node.body)
    elif isinstance(node, ast.Expr):
        return ast_to_string(node.value)
    elif isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Constant):
        return repr(node.value)
    elif isinstance(node, ast.Num):  # Python < 3.8 compatibility
        return str(node.n)
    elif isinstance(node, ast.Str):  # Python < 3.8 compatibility
        return repr(node.s)
    elif isinstance(node, ast.Bytes):  # Python < 3.8 compatibility
        return repr(node.s)
    elif isinstance(node, ast.List):
        return f"[{', '.join(ast_to_string(elt) for elt in node.elts)}]"
    elif isinstance(node, ast.Tuple):
        if len(node.elts) == 1:
            return f"({ast_to_string(node.elts[0])},)"
        return f"({', '.join(ast_to_string(elt) for elt in node.elts)})"
    elif isinstance(node, ast.Dict):
        pairs = []
        for key, value in zip(node.keys, node.values):
            pairs.append(f"{ast_to_string(key)}: {ast_to_string(value)}")
        return f"{{{', '.join(pairs)}}}"
    elif isinstance(node, ast.UnaryOp):
        op = {
            ast.USub: '-',
            ast.UAdd: '+',
            ast.Not: 'not ',
            ast.Invert: '~',
        }.get(type(node.op), str(node.op))
        return f"{op}{ast_to_string(node.operand)}"
    elif isinstance(node, ast.BinOp):
        op = {
            ast.Add: ' + ',
            ast.Sub: ' - ',
            ast.Mult: ' * ',
            ast.Div: ' / ',
            ast.FloorDiv: ' // ',
            ast.Mod: ' % ',
            ast.Pow: ' ** ',
            ast.LShift: ' << ',
            ast.RShift: ' >> ',
            ast.BitOr: ' | ',
            ast.BitXor: ' ^ ',
            ast.BitAnd: ' & ',
            ast.MatMult: ' @ ',
        }.get(type(node.op), f' {node.op} ')
        return f"({ast_to_string(node.left)}{op}{ast_to_string(node.right)})"
    elif isinstance(node, ast.BoolOp):
        op = {
            ast.And: ' and ',
            ast.Or: ' or ',
        }.get(type(node.op), f' {node.op} ')
        return f"({op.join(ast_to_string(v) for v in node.values)})"
    elif isinstance(node, ast.Compare):
        ops = []
        for op, comparator in zip(node.ops, node.comparators):
            op_str = {
                ast.Eq: ' == ',
                ast.NotEq: ' != ',
                ast.Lt: ' < ',
                ast.LtE: ' <= ',
                ast.Gt: ' > ',
                ast.GtE: ' >= ',
                ast.Is: ' is ',
                ast.IsNot: ' is not ',
                ast.In: ' in ',
                ast.NotIn: ' not in ',
            }.get(type(op), f' {op} ')
            ops.append(f"{op_str}{ast_to_string(comparator)}")
        return f"{ast_to_string(node.left)}{''.join(ops)}"
    elif isinstance(node, ast.Call):
        args = [ast_to_string(arg) for arg in node.args]
        kwargs = [f"{kw.arg}={ast_to_string(kw.value)}" for kw in node.keywords]
        all_args = args + kwargs
        
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = f"{ast_to_string(node.func.value)}.{node.func.attr}"
        else:
            func_name = ast_to_string(node.func)
            
        return f"{func_name}({', '.join(all_args)})"
    elif isinstance(node, ast.Attribute):
        return f"{ast_to_string(node.value)}.{node.attr}"
    elif isinstance(node, ast.Subscript):
        return f"{ast_to_string(node.value)}[{ast_to_string(node.slice)}]"
    elif isinstance(node, ast.Index):
        return ast_to_string(node.value)
    elif isinstance(node, ast.Slice):
        lower = ast_to_string(node.lower) if node.lower is not None else ''
        upper = ast_to_string(node.upper) if node.upper is not None else ''
        step = ast_to_string(node.step) if node.step is not None else ''
        
        if step:
            return f"{lower}:{upper}:{step}"
        elif upper:
            return f"{lower}:{upper}"
        elif lower:
            return f"{lower}:"
        else:
            return ":"
    else:
        return f"<{node.__class__.__name__} at {hex(id(node))}>"
