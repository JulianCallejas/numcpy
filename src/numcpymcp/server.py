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
                },
                "returns": {"type": "any", "description": "Result of the evaluation"},
            },
            "list_functions": {
                "description": "List available mathematical functions",
                "params": {},
                "returns": {"type": "object", "description": "Dictionary of available functions"},
            },
            "get_config": {
                "description": "Get server configuration",
                "params": {},
                "returns": {"type": "object", "description": "Server configuration"},
            },
        }
    
    def _get_method_handler(self, method_name: str):
        """Get handler for the specified method."""
        method_handlers = {
            "evaluate": self._handle_evaluate,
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
        """Handle evaluate method."""
        # TODO: Implement actual expression evaluation with AST parsing
        expression = params.get("expression")
        variables = params.get("variables", {})
        
        # For now, just return a placeholder with the expression
        return {
            "expression": expression,
            "variables": variables,
            "result": "evaluation_result_placeholder",
        }
    
    async def _handle_list_functions(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle list_functions method."""
        # TODO: Implement actual function listing from whitelisted functions
        return {
            "functions": [
                "add", "subtract", "multiply", "divide",
                "sin", "cos", "tan", "sqrt", "log", "exp"
            ]
        }
    
    async def _handle_get_config(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle get_config method."""
        return {
            "service": self.config.mcp.service_name,
            "version": self.config.mcp.service_version,
            "namespace": self.config.mcp.namespace,
            "debug": self.config.server.debug,
            "max_expression_length": 1000,  # Example configuration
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
