"""Exceptions for the MCP expression parser and validator."""

class ExpressionError(Exception):
    """Base class for all expression-related errors."""
    def __init__(self, message: str, node=None, code: str = None):
        self.message = message
        self.node = node
        self.code = code or 'expression_error'
        super().__init__(self.message)

    def to_dict(self) -> dict:
        """Convert the exception to a dictionary for JSON responses."""
        return {
            'code': self.code,
            'message': self.message,
            'node_type': type(self.node).__name__ if self.node else None,
            'node': str(self.node) if self.node else None,
        }


class InvalidExpressionError(ExpressionError):
    """Raised when an expression is syntactically invalid."""
    def __init__(self, message: str, node=None):
        super().__init__(message, node, 'invalid_expression')


class UnsupportedOperationError(ExpressionError):
    """Raised when an unsupported operation is encountered."""
    def __init__(self, operation: str, node=None):
        message = f"Unsupported operation: {operation}"
        super().__init__(message, node, 'unsupported_operation')


class UnauthorizedAccessError(ExpressionError):
    """Raised when trying to access unauthorized attributes or methods."""
    def __init__(self, name: str, node=None):
        message = f"Unauthorized access to: {name}"
        super().__init__(message, node, 'unauthorized_access')


class FunctionCallError(ExpressionError):
    """Raised when there's an error in a function call."""
    def __init__(self, func_name: str, message: str, node=None):
        full_message = f"Error in function '{func_name}': {message}"
        super().__init__(full_message, node, 'function_call_error')


class ValidationError(ExpressionError):
    """Raised when validation of an expression fails."""
    def __init__(self, message: str, node=None):
        super().__init__(message, node, 'validation_error')


class NameNotDefinedError(ExpressionError):
    """Raised when a name is not defined in the current context."""
    def __init__(self, name: str, node=None):
        message = f"Name '{name}' is not defined"
        super().__init__(message, node, 'name_not_defined')
