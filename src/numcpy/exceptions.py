"""Custom exceptions for the MCP server."""
from typing import Any, Dict, Optional

from fastapi import status


class MCPError(Exception):
    """Base exception for all MCP-related errors."""
    
    def __init__(
        self,
        message: str,
        code: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the MCP error.
        
        Args:
            message: Human-readable error message
            code: Machine-readable error code
            status_code: HTTP status code
            details: Additional error details
        """
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}
        super().__init__(message)


class MCPValidationError(MCPError):
    """Raised when input validation fails."""
    
    def __init__(
        self,
        message: str = "Validation error",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the validation error.
        
        Args:
            message: Human-readable error message
            details: Additional error details
        """
        super().__init__(
            message=message,
            code="validation_error",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details or {},
        )


class MCPEvaluationError(MCPError):
    """Raised when expression evaluation fails."""
    
    def __init__(
        self,
        message: str = "Evaluation error",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the evaluation error.
        
        Args:
            message: Human-readable error message
            details: Additional error details
        """
        super().__init__(
            message=message,
            code="evaluation_error",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details or {},
        )


class MCPInternalError(MCPError):
    """Raised for internal server errors."""
    
    def __init__(
        self,
        message: str = "Internal server error",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the internal error.
        
        Args:
            message: Human-readable error message
            details: Additional error details
        """
        super().__init__(
            message=message,
            code="internal_error",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=details or {},
        )


class MCPNotImplementedError(MCPError):
    """Raised when a requested feature is not implemented."""
    
    def __init__(
        self,
        message: str = "Not implemented",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize the not implemented error.
        
        Args:
            message: Human-readable error message
            details: Additional error details
        """
        super().__init__(
            message=message,
            code="not_implemented",
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            details=details or {},
        )
