"""
MCP (Microservice Communication Protocol) Server Implementation.

This module provides a FastAPI-based MCP server implementation that handles
mathematical expression evaluation using NumPy under the hood.
"""
import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union

from .middleware.rate_limiter import RateLimiter
from .security.logger import SecurityLogger

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response as FastAPIResponse
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .evaluation.formatter import fast_dumps

from .config import Config
from .exceptions import MCPError, MCPNotImplementedError, MCPValidationError
from .middleware.error_handling import (
    ExceptionHandlerMiddleware,
    ExceptionHandlerRoute,
)
from .evaluation.engine import EvaluationEngine
from .parser.parser import SAFE_BUILTINS, SAFE_MATH, SAFE_NUMPY
from .cache import EvaluationCache

logger = logging.getLogger(__name__)

# Type aliases
JSONType = Union[Dict[str, Any], List[Any], str, int, float, bool, None]

# MCP Request/Response Models
class MCPRequest(BaseModel):
    """Base MCP request model."""
    method: str
    params: Dict[str, Any] = Field(default_factory=dict)
    id: Optional[Union[str, int]] = None
    jsonrpc: str = "2.0"

class EvaluateRequest(BaseModel):
    """Request model for evaluation."""
    expression: str = Field(..., description="Mathematical expression to evaluate", min_length=1, max_length=10000)
    variables: Optional[Dict[str, Any]] = Field(default=None, description="Variables to use in the expression")
    include_tree: bool = Field(default=True, description="Include operation tree in response")
    profile: bool = Field(default=False, description="Enable performance profiling")
    details: bool = Field(default=False, description="Include detailed metadata in response")

    @field_validator('variables')
    def validate_variables(cls, v):
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("variables must be a dictionary")
        if len(v) > 100:
            raise ValueError("Too many variables (max 100)")
        return v

class ExecuteRequest(BaseModel):
    """Request model for execution."""
    operations: List[Dict[str, Any]] = Field(..., description="List of operations to execute", max_length=50)
    context: Optional[Dict[str, Any]] = Field(default=None, description="Shared context for operations")
    profile: bool = Field(default=False, description="Enable performance profiling")
    details: bool = Field(default=False, description="Include detailed metadata in response for all operations")

class MCPJSONResponse(FastAPIResponse):
    """Custom JSON response using optimized serialization."""
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return fast_dumps(content)

class MCPResponse(BaseModel):
    """Base MCP response model."""
    result: Optional[JSONType] = None
    error: Optional[Dict[str, Any]] = None
    id: Optional[Union[str, int]] = None
    jsonrpc: str = "2.0"

class MCPServer:
    """
    MCP Server implementation for NumPy-based calculation engine.
    
    This class implements the MCP protocol for handling mathematical expression
    evaluation requests in a microservice architecture.
    """

    def __init__(self, config: Optional[Config] = None):
        """Initialize the MCP server.
        
        Args:
            config: Server configuration. If not provided, default config is used.
        """
        self.config = config or Config()
        self._server = None
        self._resources = {}
        
        # Initialize security logger
        self.security_logger = SecurityLogger("numcpymcp.security")
        
        # Initialize evaluation engine
        self.evaluation_engine = EvaluationEngine(config={
            'max_array_size': self.config.limits.max_array_size,
            'max_recursion_depth': self.config.limits.max_recursion_depth,
            'timeout': self.config.limits.timeout,
        })
        
        # Initialize cache
        self.cache = None
        if self.config.cache.enabled:
            self.cache = EvaluationCache(
                max_size=self.config.cache.max_size,
                ttl=self.config.cache.ttl
            )
        
        # Initialize FastAPI application with MCP-specific settings
        self.app = FastAPI(
            title=self.config.mcp.service_name,
            version=self.config.mcp.service_version,
            description=self.config.mcp.description,
            default_response_class=MCPJSONResponse,
            docs_url=None,  # Disable automatic docs for MCP
            redoc_url=None,
            openapi_url=None,
        )
        
        # Use custom route class for exception handling
        self.app.router.route_class = ExceptionHandlerRoute
        
        # Set up middleware and routes
        self._setup_middleware()
        self._setup_routes()
        
        # Initialize rate limiter
        self.rate_limiter = RateLimiter(
            max_requests=self.config.security.max_requests_per_minute,
            window=60  # 1 minute window
        )
        
        # Initialize resources
        self._init_resources()
    
    def _init_resources(self) -> None:
        """Initialize server resources."""
        # Register core resources
        self._resources.update({
            'evaluation_cache': {},
            'active_sessions': set(),
            'request_counter': 0
        })

    def _setup_middleware(self) -> None:
        """Set up middleware for the FastAPI application."""
        # Error handling middleware (must be first)
        self.app.add_middleware(ExceptionHandlerMiddleware)
        
        # Add rate limiting middleware
        @self.app.middleware("http")
        async def rate_limit_middleware(request: Request, call_next):
            return await self.rate_limiter(request, call_next)
        
        # Add security middleware for request size
        @self.app.middleware("http")
        async def check_request_size(request: Request, call_next):
            if request.method == "POST":
                content_length = request.headers.get("content-length")
                if content_length:
                    max_size = self.config.security.max_request_size_bytes
                    if int(content_length) > max_size:
                        return JSONResponse(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            content={"error": {"code": -32600, "message": f"Request too large (max {max_size} bytes)"}}
                        )
            return await call_next(request)
        
        # CORS middleware with secure defaults
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"], # Changed to allow all origins as per instruction
            allow_credentials=True,
            allow_methods=["*"], # Changed to allow all methods as per instruction
            allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
            expose_headers=["X-Request-ID", "X-Request-Duration"],
            max_age=600,  # 10 minutes
        )

        # Request/Response logging and metrics middleware
        @self.app.middleware("http")
        async def mcp_middleware(request: Request, call_next):
            # Generate or get request ID
            request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
            
            # Track request start time
            start_time = asyncio.get_event_loop().time()
            
            # Log request
            logger.info(
                "MCP Request: %s %s",
                request.method,
                request.url.path,
                extra={
                    "request_id": request_id,
                    "client": request.client.host if request.client else None,
                },
            )
            
            # Update metrics
            self._resources['request_counter'] += 1
            
            try:
                # Process request
                response = await call_next(request)
                
                # Calculate request duration
                process_time = asyncio.get_event_loop().time() - start_time
                
                # Add headers
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Request-Duration"] = f"{process_time:.6f}"
                
                # Log successful response
                logger.info(
                    "MCP Response: %s %s - %s (%.3fs)",
                    request.method,
                    request.url.path,
                    response.status_code,
                    process_time,
                    extra={"request_id": request_id, "duration": process_time},
                )
                
                return response
                
            except Exception as exc:
                # Log error with request context
                logger.exception(
                    "MCP Error: %s",
                    str(exc),
                    extra={
                        "request_id": request_id,
                        "path": request.url.path,
                        "method": request.method,
                    },
                )
                raise
    
    def _get_allowed_origins(self) -> List[str]:
        """Get the list of allowed CORS origins."""
        # In production, replace with actual allowed origins
        if self.config.server.debug:
            return ["*"]
        return [
            f"http://{self.config.server.host}",
            f"https://{self.config.server.host}",
            f"http://{self.config.server.host}:{self.config.server.port}",
            f"https://{self.config.server.host}:{self.config.server.port}",
        ]

    def _setup_routes(self) -> None:
        """Set up API routes for MCP protocol endpoints."""
        @self.app.api_route("/", methods=["GET"])
        async def root() -> Dict[str, Any]:
            """Root endpoint that provides a welcome message and lists available endpoints."""
            base_url = f"http://{self.config.server.host}:{self.config.server.port}"
            return {
                "status": "running",
                "service": self.config.mcp.service_name,
                "version": self.config.mcp.service_version,
                "description": self.config.mcp.description,
                "endpoints": [
                    {
                        "path": "/",
                        "methods": ["GET"],
                        "description": "Root endpoint with service information"
                    },
                    {
                        "path": "/health",
                        "methods": ["GET", "HEAD"],
                        "description": "Health check endpoint"
                    },
                    {
                        "path": "/mcp/discovery",
                        "methods": ["GET"],
                        "description": "MCP discovery endpoint for LLMs with detailed API documentation"
                    },
                    {
                        "path": "/.well-known/mcp",
                        "methods": ["GET", "HEAD"],
                        "description": "Standard MCP discovery endpoint"
                    },
                    {
                        "path": f"/{self.config.mcp.namespace}/jsonrpc",
                        "methods": ["POST"],
                        "description": "Main JSON-RPC 2.0 endpoint for MCP operations"
                    },
                    {
                        "path": f"/{self.config.mcp.namespace}/evaluate",
                        "methods": ["POST"],
                        "description": "Legacy endpoint for evaluating a single expression"
                    }
                ],
                "documentation": f"{base_url}/mcp/discovery",
                "timestamp": asyncio.get_event_loop().time()
            }
            
        @self.app.api_route("/health", methods=["GET", "HEAD"])
        async def health_check() -> Dict[str, Any]:
            """Health check endpoint."""
            return {
                "status": "healthy",
                "version": self.config.mcp.service_version,
                "service": self.config.mcp.service_name,
                "timestamp": asyncio.get_event_loop().time(),
                "requests_processed": self._resources.get('request_counter', 0),
            }
            
        @self.app.api_route("/mcp/discovery", methods=["GET"])
        async def mcp_discovery_endpoint() -> Dict[str, Any]:
            """MCP discovery endpoint for LLMs.
            
            Provides information about the MCP server's capabilities and how to use it.
            """
            base_url = f"http://{self.config.server.host}:{self.config.server.port}"
            
            return {
                "service": {
                    "name": self.config.mcp.service_name,
                    "version": self.config.mcp.service_version,
                    "description": self.config.mcp.description,
                    "documentation": f"{base_url}/.well-known/mcp",
                },
                "endpoints": [
                    {
                        "path": f"/{self.config.mcp.namespace}/jsonrpc",
                        "methods": ["POST"],
                        "description": "Main JSON-RPC 2.0 endpoint for all MCP operations",
                        "example_request": {
                            "jsonrpc": "2.0",
                            "method": "evaluate",
                            "params": {
                                "expression": "np.mean([1, 2, 3, 4, 5])",
                                "expression": "2 + 2 * 2",
                                "variables": {},
                                "include_tree": True,
                                "details": True,
                                "profile": False
                            },
                            "id": 1
                        },
                        "example_response": {
                            "jsonrpc": "2.0",
                            "result": 6.0,
                            "id": 1
                        },
                        "example_response_with_details": {
                            "jsonrpc": "2.0",
                            "result": 6.0,
                            "metadata": {
                                "execution_time": 0.00123,
                                "expression": "2 + 2 * 2",
                                "operation_tree": {
                                    "operation": "add",
                                    "left": 2,
                                    "right": {
                                        "operation": "multiply",
                                        "left": 2,
                                        "right": 2
                                    }
                                },
                                "evaluated_at": "2023-01-01T00:00:00Z"
                            },
                            "id": 1
                        }
                    },
                    {
                        "path": f"/{self.config.mcp.namespace}/evaluate",
                        "methods": ["POST"],
                        "description": "Legacy endpoint for evaluating a single expression",
                        "example_request": {
                            "expression": "2 + 2 * 2"
                        }
                    },
                    {
                        "path": "/health",
                        "methods": ["GET", "HEAD"],
                        "description": "Health check endpoint"
                    }
                ],
                "capabilities": {
                    "evaluation": {
                        "supported": True,
                        "max_expression_length": 10000,
                        "max_variables": 100,
                        "supported_functions": ["numpy", "math", "builtins"],
                        "variables_supported": True,
                        "batch_operations": True,
                        "response_details": {
                            "supported": True,
                            "parameter": "details",
                            "default": False,
                            "description": "When true, includes additional metadata in the response"
                        },
                        "operation_references": {
                            "supported": True,
                            "description": "Reference results from previous operations using $ref",
                            "example": {"$ref": "operation_id"}
                        }
                    },
                    "security": {
                        "authentication_required": False,
                        "rate_limiting": True,
                        "max_requests_per_minute": self.config.security.max_requests_per_minute,
                        "max_request_size": f"{self.config.security.max_request_size_bytes} bytes"
                    },
                    "performance": {
                        "caching_enabled": self.config.cache.enabled,
                        "cache_ttl_seconds": self.config.cache.ttl if self.config.cache.enabled else None,
                        "cache_max_size": self.config.cache.max_size if self.config.cache.enabled else None
                    }
                },
                "examples": {
                    "evaluate_expression": {
                        "minimal_request": {
                            "jsonrpc": "2.0",
                            "method": "evaluate",
                            "params": {
                                "expression": "np.mean([1, 2, 3, 4, 5])",
                                "details": False
                            },
                        "id": 1
                        },
                        "detailed_request": {
                            "jsonrpc": "2.0",
                            "method": "evaluate",
                            "params": {
                                "expression": "np.mean([1, 2, 3, 4, 5])",
                                "variables": {"data": [1, 2, 3, 4, 5]},
                                "include_tree": True,
                                "details": True,
                                "profile": False
                            },
                        "id": 1
                        },
                        "minimal_response": {
                            "jsonrpc": "2.0",
                            "result": 3.0,
                            "id": 1
                        },
                        "detailed_response": {
                            "jsonrpc": "2.0",
                            "result": 3.0,
                            "metadata": {
                                "execution_time": 0.00045,
                                "expression": "np.mean([1, 2, 3, 4, 5])",
                                "operation_tree": {
                                "operation": "function",
                                "name": "mean",
                                "module": "numpy",
                                "arguments": [
                                    {
                                    "type": "list",
                                    "value": [1, 2, 3, 4, 5]
                                    }
                                ]
                                },
                                "evaluated_at": "2023-01-01T00:00:00Z"
                            },
                            "id": 1
                        }
                    },
                    "batch_operations_with_references": {
                        "description": "Example showing how to use $ref to reference results from previous operations",
                        "request": {
                            "jsonrpc": "2.0",
                            "method": "execute",
                            "params": {
                                "operations": [
                                {
                                    "id": "op1",
                                    "expression": "x * y",
                                    "variables": {"x": 2, "y": 5}
                                },
                                {
                                    "id": "op2",
                                    "expression": "result + 10",
                                    "variables": {
                                    "result": {"$ref": "op1"}
                                    },
                                    "details": True
                                }
                                ],
                                "context": {
                                "multiplier": 2
                                },
                                "details": True
                            },
                            "id": 1
                        },
                        "response": {
                            "jsonrpc": "2.0",
                            "result": {
                                "results": [
                                {
                                    "id": "op1",
                                    "result": 10,
                                    "success": True,
                                    "metadata": {
                                    "execution_time": 0.0001,
                                    "expression": "x * y",
                                    "evaluated_at": "2023-01-01T00:00:01Z"
                                    }
                                },
                                {
                                    "id": "op2",
                                    "result": 20,
                                    "success": True,
                                    "metadata": {
                                    "execution_time": 0.0002,
                                    "expression": "result + 10",
                                    "resolved_references": ["op1"],
                                    "evaluated_at": "2023-01-01T00:00:02Z"
                                    }
                                }
                                ],
                                "summary": {
                                "total": 2,
                                "successful": 2,
                                "failed": 0,
                                "total_execution_time": 0.0003
                                }
                            },
                            "id": 1
                        }
                    }
                },
                "mcp": {
                    "name": self.config.mcp.service_name,
                    "version": self.config.mcp.service_version,
                    "namespace": self.config.mcp.namespace,
                    "methods": self._get_available_methods()
                }
            }

        @self.app.api_route("/.well-known/mcp", methods=["GET", "HEAD"])
        async def mcp_discovery() -> Dict[str, Any]:
            """MCP discovery endpoint.
            
            Returns:
                Dict containing MCP service discovery information.
            """
            return {
                "name": self.config.mcp.service_name,
                "version": self.config.mcp.service_version,
                "namespace": self.config.mcp.namespace,
                "methods": self._get_available_methods(),
                "capabilities": {
                    "expressions": True,
                    "batch_operations": True,
                    "authentication": False,
                    "rate_limiting": True,
                    "max_expression_length": 10000,
                    "max_variables": 100,
                    "max_operations_per_request": 50,
                    "max_request_size": f"{self.config.security.max_request_size_bytes} bytes"
                },
                "documentation": f"https://{self.config.server.host}:{self.config.server.port}/docs",
                "security": {
                    "enabled": True,
                    "features": [
                        "request_validation",
                        "rate_limiting",
                        "expression_sandboxing",
                        "variable_restrictions"
                    ]
                }
            }
        
        @self.app.post(f"/{self.config.mcp.namespace}/jsonrpc")
        async def handle_jsonrpc(request: MCPRequest) -> MCPResponse:
            """Handle JSON-RPC 2.0 requests.
            
            This is the main entry point for MCP protocol requests.
            """
            try:
                # Validate request
                if request.jsonrpc != "2.0":
                    raise MCPValidationError(
                        message="Invalid JSON-RPC version. Only 2.0 is supported.",
                        code="invalid_request",
                    )
                
                # Ensure params is a dictionary and set default details to False
                params = request.params or {}
                if not isinstance(params, dict):
                    params = {}
                
                # Ensure details is set to False by default if not specified
                if 'details' not in params:
                    params['details'] = False
                    
                # Route to appropriate handler
                handler = self._get_method_handler(request.method)
                handler_result = await handler(params)
                
                # For _handle_evaluate responses
                if isinstance(handler_result, dict) and 'success' in handler_result:
                    if handler_result['success']:
                        # For successful responses, return just the result
                        return MCPResponse(
                            result=handler_result.get('result'),
                            id=request.id,
                        )
                    else:
                        # For errors, only include basic error info unless details is True
                        error_info = {
                            'code': handler_result.get('error', {}).get('code', -32000),
                            'message': handler_result.get('error', {}).get('message', 'Unknown error')
                        }
                        
                        # Only include additional error details if details is True
                        if params.get('details'):
                            if 'data' in handler_result.get('error', {}):
                                error_info['data'] = handler_result['error']['data']
                            if 'expression' in handler_result:
                                error_info['expression'] = handler_result['expression']
                        
                        return MCPResponse(
                            error=error_info,
                            id=request.id,
                        )
                
                # For other handlers that return results directly
                return MCPResponse(
                    result=handler_result,
                    id=request.id,
                )
                
            except MCPError as e:
                return MCPResponse(
                    error={
                        "code": e.code,
                        "message": e.message,
                        "data": e.data if hasattr(e, 'data') else None,
                    },
                    id=request.id if hasattr(request, 'id') else None,
                )
            except Exception as e:
                logger.exception("Unexpected error in JSON-RPC handler")
                return MCPResponse(
                    error={
                        "code": -32603,
                        "message": "Internal server error",
                        "data": {"type": type(e).__name__, "message": str(e)},
                    },
                    id=request.id if hasattr(request, 'id') else None,
                )
        
        @self.app.post(f"/{self.config.mcp.namespace}/evaluate")
        async def evaluate_expression(request: Request) -> Dict[str, Any]:
            """Evaluate a mathematical expression (legacy endpoint)."""
            try:
                data = await request.json()
                expression = data.get("expression")
                
                if not expression:
                    raise MCPValidationError(
                        message="Expression is required",
                        code="missing_expression",
                    )
                
                # Prepare parameters for _handle_evaluate
                params = {
                    "expression": expression,
                    "variables": data.get("variables"),
                    "include_tree": data.get("include_tree", True),
                    "profile": data.get("profile", False),
                    "details": data.get("details", False)  # Default to False for minimal response
                }
                
                # Use the JSON-RPC handler for actual processing
                result = await self._handle_evaluate(params)
                return {"result": result}
                
            except MCPError as e:
                raise  # Let the exception handler deal with it
            except Exception as e:
                logger.exception("Error in evaluate endpoint")
                raise MCPError(
                    message="Internal server error",
                    code="internal_error",
                    status_code=500,
                ) from e
    
    def _get_available_methods(self) -> Dict[str, Dict[str, Any]]:
        """Get available MCP methods with metadata."""
        return {
            "evaluate": {
                "description": "Evaluate a mathematical expression",
                "params": {
                    "expression": {"type": "string", "required": True, "description": "Mathematical expression to evaluate"},
                    "variables": {"type": "object", "required": False, "description": "Optional variables to use in the expression"},
                    "include_tree": {"type": "boolean", "required": False, "description": "Include operation tree in response (default: true)"},
                    "profile": {"type": "boolean", "required": False, "description": "Enable performance profiling (default: false)"},
                },
                "returns": {"type": "object", "description": "Result of the evaluation with metadata"},
            },
            "execute": {
                "description": "Execute a structured JSON request with multiple expressions",
                "params": {
                    "operations": {"type": "array", "required": True, "description": "Array of operations to execute"},
                    "context": {"type": "object", "required": False, "description": "Shared context for all operations"},
                },
                "returns": {"type": "object", "description": "Results of all operations"},
            },
            "list_functions": {
                "description": "List available mathematical functions",
                "params": {
                    "category": {"type": "string", "required": False, "description": "Filter by category (builtins, math, numpy)"},
                    "search": {"type": "string", "required": False, "description": "Search for functions by name"},
                },
                "returns": {"type": "object", "description": "Dictionary of available functions organized by category"},
            },
            "get_config": {
                "description": "Get server configuration",
                "params": {},
                "returns": {"type": "object", "description": "Server configuration including limits and capabilities"},
            },
        }
    
    def _get_method_handler(self, method_name: str):
        """Get handler for the specified method."""
        method_handlers = {
            "evaluate": self._handle_evaluate,
            "execute": self._handle_execute,
            "list_functions": self._handle_list_functions,
            "get_config": self._handle_get_config,
        }
        
        if method_name not in method_handlers:
            raise MCPNotImplementedError(
                message=f"Method '{method_name}' not found",
                code="method_not_found",
            )
            
        return method_handlers[method_name]
    
    async def _handle_evaluate(self, params: Dict[str, Any], request: Optional[Request] = None) -> Any:
        """Handle evaluate method.
        
        Evaluates a mathematical expression and returns the result along with
        metadata including the operation tree.
        
        Args:
            params: Dictionary containing:
                - expression (str): The mathematical expression to evaluate
                - variables (dict, optional): Variables to use in the expression
                - include_tree (bool, optional): Whether to include operation tree
                - profile (bool, optional): Whether to enable profiling
                - details (bool, optional): Whether to include detailed metadata (default: True)
            request: The FastAPI request object (optional, used for logging)
                
        Returns:
            Dictionary containing the evaluation result and metadata.
            
        Raises:
            MCPValidationError: If input validation fails
        """
        try:
            # Validate params using the Pydantic model
            evaluate_request = EvaluateRequest(**params)
            
            expression = evaluate_request.expression
            variables = evaluate_request.variables or {}
            include_tree = evaluate_request.include_tree
            profile = evaluate_request.profile
            include_details = evaluate_request.details
            
            # Log the evaluation request for security monitoring
            if request:
                self.security_logger.log_security_event(
                    event_type="evaluation_request",
                    request=request,
                    details={
                        "expression_length": len(expression),
                        "has_variables": bool(variables),
                        "include_tree": include_tree,
                        "profile": profile
                    },
                    severity="INFO"
                )
                
        except ValidationError as e:
            # Log validation failures
            if request:
                self.security_logger.log_validation_failure(
                    request=request,
                    error_message=str(e),
                    expression=params.get('expression'),
                    variables=params.get('variables')
                )
            raise MCPValidationError(
                message=str(e),
                code="validation_error"
            )
        
        # Security check: allow_variables
        if variables and not self.config.security.allow_variables:
            raise MCPValidationError("Variables are disabled by security policy")
        
        # Check cache first (only if not profiling, as profiling implies we want to run it)
        cache_key = f"{expression}:{str(variables)}:details={include_details}:tree={include_tree}:profile={profile}"
        if self.cache and not profile:
            cached_result = self.cache.get(cache_key)
            if cached_result:
                logger.info("Cache hit for expression with details=%s: %s", include_details, expression)
                return cached_result

        # Evaluate the expression
        result = await self.evaluation_engine.evaluate(
            expression=expression,
            context=variables,
            profile=profile
        )
        
        # Build response with minimal information by default
        response = {
            "success": result.success,
        }
        
        if result.success:
            # For successful results, include the result but not metadata unless requested
            if include_details:
                # Include full result with metadata if details are enabled
                response["result"] = result.result
                response["expression"] = expression
                response["metadata"] = result.metadata
                
                # Add operation tree if requested
                if include_tree:
                    response["operation_tree"] = self.evaluation_engine.generate_operation_tree(
                        expression=expression,
                        context=variables
                    )
            else:
                # For minimal response, only include the actual data without metadata
                if hasattr(result.result, 'get') and isinstance(result.result, dict):
                    # If result is a dict with data field (like numpy array result)
                    response["result"] = result.result.get('data', result.result)
                else:
                    response["result"] = result.result
            
            # Cache the successful response (only if not profiling)
            if self.cache and not profile and result.success:
                self.cache.set(cache_key, response)
        else:
            # For errors, always include the error details
            response["error"] = {
                'code': result.error.get('code'),
                'message': result.error.get('message')
            }
            
            # Only include additional error details if requested
            if include_details:
                response["error"].update({
                    'data': result.error.get('data'),
                    'expression': expression
                })
            
        return response
    
    async def _resolve_references(self, value: Any, results_by_id: Dict[str, Any], visited: Optional[set] = None) -> Any:
        """Recursively resolve $ref references in a value.
        
        Args:
            value: The value that might contain references
            results_by_id: Dictionary of operation results by ID
            visited: Set of already visited references to detect cycles
            
        Returns:
            The value with all references resolved
            
        Raises:
            MCPValidationError: If a reference is invalid or a cycle is detected
        """
        if visited is None:
            visited = set()
            
        if isinstance(value, dict):
            # Handle $ref object
            if len(value) == 1 and "$ref" in value:
                ref = value["$ref"]
                if not isinstance(ref, str):
                    raise MCPValidationError(
                        f"Invalid reference: {ref} must be a string",
                        code="invalid_reference"
                    )
                
                # Check for circular references
                if ref in visited:
                    raise MCPValidationError(
                        f"Circular reference detected: {ref}",
                        code="circular_reference"
                    )
                
                # Check if referenced operation exists
                if ref not in results_by_id:
                    raise MCPValidationError(
                        message=f"Referenced operation not found: {ref}",
                        details={"code": "operation_not_found"}
                    )
                    
                # Get the referenced result
                result = results_by_id[ref]
                if not result["success"]:
                    error_msg = result.get('error', {}).get('message', 'Unknown error')
                    error_data = {
                        "operation_id": ref,
                        "error": result.get("error", {})
                    }
                    raise MCPValidationError(
                        message=f"Referenced operation {ref} failed: {error_msg}",
                        details=error_data
                    )
                
                # Extract the result value, using the 'data' field if it exists
                result_value = result.get("result", {})
                if isinstance(result_value, dict) and "data" in result_value:
                    return result_value["data"]
                return result_value
                
            # Recursively process dictionary
            return {
                k: await self._resolve_references(v, results_by_id, set(visited))
                for k, v in value.items()
            }
        elif isinstance(value, list):
            # Recursively process list
            return [
                await self._resolve_references(item, results_by_id, set(visited))
                for item in value
            ]
        return value

    async def _handle_execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle execute method for batch operations.
        
        Executes multiple operations in a structured JSON request format.
        Each operation can reference results from previous operations using $ref.
        
        Args:
            params: Dictionary containing:
                - operations (list): List of operations to execute, each with:
                    - expression (str): The mathematical expression
                    - variables (dict, optional): Variables for this operation
                    - id (str, optional): Identifier for this operation
                    - profile (bool, optional): Enable profiling for this operation
                    - include_tree (bool, optional): Include operation tree in response
                    - details (bool, optional): Include detailed metadata in response (default: True)
                - context (dict, optional): Shared context for all operations
                - details (bool, optional): Global setting for details (overrides per-operation if set)
                    
        Returns:
            Dictionary containing results for all operations.
                
        Raises:
            MCPValidationError: If input validation fails
        """
        try:
            # Validate the request
            execute_request = ExecuteRequest(**params)
            operations = execute_request.operations
            shared_context = execute_request.context or {}
            global_details = params.get('details', True)  # Default to True for backward compatibility
            
            if not operations:
                raise MCPValidationError(
                    message="At least one operation is required",
                    code="missing_operations"
                )
                
            if len(operations) > 50:  # Enforce maximum batch size
                raise MCPValidationError(
                    message="Maximum number of operations (50) exceeded",
                    code="too_many_operations"
                )
                
            # Process operations in order
            results = {}
            results_by_id = {}
            
            for op in operations:
                # Get operation parameters with defaults
                op_id = op.get('id')
                expression = op.get('expression')
                op_vars = op.get('variables', {})
                profile = op.get('profile', False)
                include_tree = op.get('include_tree', True)
                details = op.get('details', global_details)  # Use operation-specific or global details setting
                
                # Validate required fields
                if not expression:
                    raise MCPValidationError(
                        message="Missing required field 'expression' in operation",
                        code="missing_expression"
                    )
                    
                # Resolve references in variables
                try:
                    resolved_vars = await self._resolve_references(
                        op_vars, 
                        results_by_id
                    )
                except MCPValidationError as e:
                    raise MCPValidationError(
                        message=f"Error resolving references in operation {op_id or ''}: {str(e)}",
                        code="invalid_reference"
                    )
                
                # Combine shared context with operation-specific variables
                # Operation variables take precedence over shared context
                all_vars = {**shared_context, **resolved_vars}
                
                # Execute the operation
                try:
                    # Use the evaluate handler for each operation
                    result = await self._handle_evaluate({
                        'expression': expression,
                        'variables': all_vars,
                        'include_tree': include_tree,
                        'profile': profile,
                        'details': details
                    })
                    
                    # Store the result with the operation ID if provided
                    if op_id is not None:
                        results_by_id[op_id] = result
                        results[op_id] = result
                    else:
                        # If no ID, just add to results list with index
                        results[str(len(results))] = result
                        
                except MCPError as e:
                    # If an operation fails, include the error in the results
                    error_result = {
                        'success': False,
                        'error': {
                            'code': e.code,
                            'message': e.message,
                            'data': e.data
                        }
                    }
                    
                    # Include expression in error response if details are enabled
                    if details:
                        error_result['expression'] = expression
                    
                    if op_id is not None:
                        results_by_id[op_id] = error_result
                        results[op_id] = error_result
                    else:
                        # If no ID, just add to results list with index
                        results[str(len(results))] = error_result
                    
                    # Continue with next operation even if one fails
                    continue
                    
            return {'results': results}
            
        except MCPError:
            raise
        except Exception as e:
            logger.exception("Unexpected error in execute handler")
            raise MCPError(
                message="Internal server error during batch execution",
                code="execution_error",
                status_code=500
            ) from e
        
        # Calculate summary statistics
        successful = sum(1 for r in results if r.get("success", False))
        failed = len(results) - successful
        
        return {
            "operations": results,
            "summary": {
                "total": len(results),
                "successful": successful,
                "failed": failed,
            }
        }

    async def _handle_list_functions(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle list_functions method.
        
        Returns a comprehensive list of all available functions organized by category.
        
        Args:
            params: Optional parameters:
                - category (str, optional): Filter by category (builtins, math, numpy)
                - search (str, optional): Search for functions by name
                
        Returns:
            Dictionary containing available functions organized by category.
        """
        category_filter = params.get("category", None)
        search_term = params.get("search", "").lower()
        
        # Build function lists
        functions = {
            "builtins": {
                "description": "Python built-in functions",
                "functions": list(SAFE_BUILTINS.keys())
            },
            "math": {
                "description": "Mathematical functions from math module",
                "functions": list(SAFE_MATH.keys())
            },
            "numpy": {
                "description": "NumPy array and mathematical functions",
                "functions": list(SAFE_NUMPY.keys())
            }
        }
        
        # Apply category filter
        if category_filter:
            if category_filter not in functions:
                raise MCPValidationError(
                    message=f"Invalid category: {category_filter}",
                    code="invalid_category",
                )
            functions = {category_filter: functions[category_filter]}
        
        # Apply search filter
        if search_term:
            for category in functions:
                functions[category]["functions"] = [
                    f for f in functions[category]["functions"]
                    if search_term in f.lower()
                ]
        
        return {
            "categories": functions,
            "total_count": sum(len(cat["functions"]) for cat in functions.values()),
            "namespace": self.config.mcp.namespace,
        }
    
    async def _handle_get_config(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle get_config method.
        
        Returns the server configuration including limits and capabilities.
        
        Args:
            params: Optional parameters (currently unused)
            
        Returns:
            Dictionary containing server configuration.
        """
        return {
            "service": {
                "name": self.config.mcp.service_name,
                "version": self.config.mcp.service_version,
                "namespace": self.config.mcp.namespace,
                "description": self.config.mcp.description,
            },
            "server": {
                "host": self.config.server.host,
                "port": self.config.server.port,
                "debug": self.config.server.debug,
            },
            "limits": {
                "max_array_size": self.evaluation_engine.max_array_size,
                "max_recursion_depth": self.evaluation_engine.max_recursion_depth,
                "timeout": self.evaluation_engine.timeout,
            },
            "capabilities": {
                "expressions": True,
                "batch_operations": False,
                "authentication": False,
                "operation_tree": True,
            },
        }

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        """Async context manager for server lifecycle management."""
        # Startup code
        logger.info("Starting MCP server...")
        logger.info("Service: %s v%s", self.config.mcp.service_name, self.config.mcp.service_version)
        logger.info("Listening on: %s:%s", self.config.server.host, self.config.server.port)
        
        # Set up signal handlers for graceful shutdown
        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()
        
        # Start the server in the background
        server_task = asyncio.create_task(self._run_server())
        
        try:
            yield  # Server is now running
        finally:
            # Shutdown code
            logger.info("Shutting down MCP server...")
            stop_event.set()
            
            # Cancel the server task
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
                
            # Clean up resources
            await self._cleanup_resources()
            logger.info("MCP server stopped")
    
    async def _run_server(self):
        """Run the Uvicorn server."""
        import uvicorn
        
        config = uvicorn.Config(
            app=self.app,
            host=self.config.server.host,
            port=self.config.server.port,
            log_level=self.config.server.log_level.lower(),
            reload=self.config.server.reload,
            lifespan="on",  # Use our lifespan handler
        )
        
        self._server = uvicorn.Server(config)
        
        try:
            await self._server.serve()
        except asyncio.CancelledError:
            logger.info("Received shutdown signal, stopping server...")
            if self._server:
                self._server.should_exit = True
        except Exception as e:
            logger.exception("Error in MCP server")
            raise
    
    async def _cleanup_resources(self) -> None:
        """Clean up server resources."""
        # Close any open connections, file handles, etc.
        logger.info("Cleaning up resources...")
        
        # Clear evaluation cache
        if self.cache:
            self.cache.clear()
        
        # Close active sessions
        if 'active_sessions' in self._resources:
            self._resources['active_sessions'].clear()
        
        logger.info("Resources cleaned up")
    
    async def start(self) -> None:
        """Start the MCP server.
        
        This is a convenience method that runs the server until shutdown.
        For more control, use the lifespan context manager directly.
        """
        try:
            async with self.lifespan(self.app):
                # The server will run until interrupted
                while True:
                    await asyncio.sleep(3600)  # Sleep in 1-hour chunks
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.info("Received shutdown signal")
        except Exception as e:
            logger.exception("Fatal error in MCP server")
            raise
    
    async def stop(self) -> None:
        """Stop the MCP server gracefully."""
        if self._server:
            self._server.should_exit = True
