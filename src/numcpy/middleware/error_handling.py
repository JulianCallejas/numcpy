"""Error handling middleware for the MCP server."""
import json
import logging
from typing import Any, Callable, Dict, Optional

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from ..exceptions import MCPError

logger = logging.getLogger(__name__)


def format_error_response(
    status_code: int,
    message: str,
    code: str,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Format an error response in the MCP format.
    
    Args:
        status_code: HTTP status code
        message: Human-readable error message
        code: Machine-readable error code
        details: Additional error details
        
    Returns:
        Formatted error response
    """
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
        }
    }


class ExceptionHandlerMiddleware(BaseHTTPMiddleware):
    """Middleware for handling exceptions and formatting error responses."""
    
    async def dispatch(
        self, request: Request, call_next: Callable
    ) -> Response:
        """Handle exceptions and format error responses."""
        try:
            return await call_next(request)
            
        except MCPError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content=format_error_response(
                    status_code=exc.status_code,
                    message=str(exc),
                    code=exc.code,
                    details=exc.details,
                ),
            )
            
        except RequestValidationError as exc:
            errors = []
            for error in exc.errors():
                error_info = {
                    "loc": ".".join(str(loc) for loc in error["loc"] if loc != "body"),
                    "msg": error["msg"],
                    "type": error["type"],
                }
                if "ctx" in error:
                    error_info["context"] = error["ctx"]
                errors.append(error_info)
                
            return JSONResponse(
                status_code=422,
                content=format_error_response(
                    status_code=422,
                    message="Validation error",
                    code="validation_error",
                    details={"errors": errors},
                ),
            )
            
        except Exception as exc:
            logger.exception("Unhandled exception")
            return JSONResponse(
                status_code=500,
                content=format_error_response(
                    status_code=500,
                    message="Internal server error",
                    code="internal_error",
                    details={"exception": str(exc)},
                ),
            )


class ExceptionHandlerRoute(APIRoute):
    """Custom route class that handles exceptions and formats error responses."""
    
    def get_route_handler(self) -> Callable:
        """Get the route handler with exception handling."""
        original_route_handler = super().get_route_handler()

        async def custom_route_handler(request: Request) -> Response:
            try:
                return await original_route_handler(request)
            except Exception as exc:
                # This will be handled by the middleware
                raise exc

        return custom_route_handler
