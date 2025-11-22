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

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import Config
from .exceptions import MCPError, MCPNotImplementedError, MCPValidationError
from .middleware.error_handling import (
    ExceptionHandlerMiddleware,
    ExceptionHandlerRoute,
)
from .evaluation.engine import EvaluationEngine
from .parser.parser import SAFE_BUILTINS, SAFE_MATH, SAFE_NUMPY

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
        
        # Initialize evaluation engine
        self.evaluation_engine = EvaluationEngine(config={
            'max_array_size': getattr(self.config, 'max_array_size', 1_000_000),
            'max_recursion_depth': getattr(self.config, 'max_recursion_depth', 10),
            'timeout': getattr(self.config, 'timeout', 10.0),
        })
        
        # Initialize FastAPI application with MCP-specific settings
        self.app = FastAPI(
            title=self.config.mcp.service_name,
            version=self.config.mcp.service_version,
            description=self.config.mcp.description,
            default_response_class=JSONResponse,
            docs_url=None,  # Disable automatic docs for MCP
            redoc_url=None,
            openapi_url=None,
        )
        
        # Use custom route class for exception handling
        self.app.router.route_class = ExceptionHandlerRoute
        
        # Set up middleware and routes
        self._setup_middleware()
        self._setup_routes()
        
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
        
        # CORS middleware with secure defaults
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=self._get_allowed_origins(),
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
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
                    "batch_operations": False,
                    "authentication": False,
                },
                "documentation": f"https://{self.config.server.host}:{self.config.server.port}/docs",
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
                
                # Route to appropriate handler
                handler = self._get_method_handler(request.method)
                result = await handler(request.params)
                
                return MCPResponse(
                    result=result,
                    id=request.id,
                )
                
            except MCPError as e:
                return MCPResponse(
                    error={
                        "code": e.code,
                        "message": e.message,
                        "data": e.data,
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
                
                # Use the JSON-RPC handler for actual processing
                result = await self._handle_evaluate({"expression": expression})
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
    
    async def _handle_evaluate(self, params: Dict[str, Any]) -> Any:
        """Handle evaluate method.
        
        Evaluates a mathematical expression and returns the result along with
        metadata including the operation tree.
        
        Args:
            params: Dictionary containing:
                - expression (str): The mathematical expression to evaluate
                - variables (dict, optional): Variables to use in the expression
                - include_tree (bool, optional): Whether to include operation tree
                
        Returns:
            Dictionary containing the evaluation result and metadata.
        """
        expression = params.get("expression")
        if not expression:
            raise MCPValidationError(
                message="Expression is required",
                code="missing_expression",
            )
        
        variables = params.get("variables", {})
        include_tree = params.get("include_tree", True)
        
        # Evaluate the expression
        result = await self.evaluation_engine.evaluate(
            expression=expression,
            context=variables
        )
        
        # Build response
        response = {
            "expression": expression,
            "success": result.success,
        }
        
        if result.success:
            response["result"] = result.result
            response["metadata"] = result.metadata
            
            # Add operation tree if requested
            if include_tree:
                response["operation_tree"] = self.evaluation_engine.generate_operation_tree(
                    expression=expression,
                    context=variables
                )
        else:
            response["error"] = result.error
            
        return response
    
    async def _handle_execute(self, params: Dict[str, Any]) -> Any:
        """Handle execute method for batch operations.
        
        Executes multiple operations in a structured JSON request format.
        Each operation can be an expression evaluation with its own variables.
        
        Args:
            params: Dictionary containing:
                - operations (list): List of operations to execute, each with:
                    - expression (str): The mathematical expression
                    - variables (dict, optional): Variables for this operation
                    - id (str, optional): Identifier for this operation
                - context (dict, optional): Shared context for all operations
                
        Returns:
            Dictionary containing results for all operations.
        """
        operations = params.get("operations", [])
        if not operations:
            raise MCPValidationError(
                message="Operations list is required",
                code="missing_operations",
            )
        
        if not isinstance(operations, list):
            raise MCPValidationError(
                message="Operations must be a list",
                code="invalid_operations",
            )
        
        shared_context = params.get("context", {})
        
        # Process each operation
        results = []
        for idx, operation in enumerate(operations):
            if not isinstance(operation, dict):
                results.append({
                    "id": operation.get("id", f"op_{idx}"),
                    "success": False,
                    "error": {
                        "code": "invalid_operation",
                        "message": "Each operation must be a dictionary"
                    }
                })
                continue
            
            expression = operation.get("expression")
            if not expression:
                results.append({
                    "id": operation.get("id", f"op_{idx}"),
                    "success": False,
                    "error": {
                        "code": "missing_expression",
                        "message": "Expression is required for each operation"
                    }
                })
                continue
            
            # Merge shared context with operation-specific variables
            operation_context = {**shared_context, **operation.get("variables", {})}
            
            # Evaluate the expression
            result = await self.evaluation_engine.evaluate(
                expression=expression,
                context=operation_context
            )
            
            # Build operation result
            op_result = {
                "id": operation.get("id", f"op_{idx}"),
                "expression": expression,
                "success": result.success,
            }
            
            if result.success:
                op_result["result"] = result.result
                op_result["metadata"] = result.metadata
            else:
                op_result["error"] = result.error
            
            results.append(op_result)
        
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
        if 'evaluation_cache' in self._resources:
            self._resources['evaluation_cache'].clear()
        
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
