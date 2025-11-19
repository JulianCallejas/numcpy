"""MCP server implementation."""
import asyncio
import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Config
from .exceptions import MCPError, MCPNotImplementedError
from .middleware.error_handling import (
    ExceptionHandlerMiddleware,
    ExceptionHandlerRoute,
)

logger = logging.getLogger(__name__)

class MCPServer:
    """MCP server implementation."""

    def __init__(self, config: Config):
        """Initialize the MCP server.
        
        Args:
            config: Server configuration
        """
        self.config = config
        self.app = FastAPI(
            title=config.mcp.service_name,
            version=config.mcp.service_version,
            description=config.mcp.description,
            default_response_class=JSONResponse,
        )
        
        # Use custom route class for exception handling
        self.app.router.route_class = ExceptionHandlerRoute
        
        # Set up middleware and routes
        self._setup_middleware()
        self._setup_routes()

    def _setup_middleware(self) -> None:
        """Set up middleware for the FastAPI application."""
        # Error handling middleware (must be first)
        self.app.add_middleware(ExceptionHandlerMiddleware)
        
        # CORS middleware
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Request/Response logging middleware
        @self.app.middleware("http")
        async def log_requests(request: Request, call_next):
            request_id = request.headers.get("x-request-id")
            logger.info(
                "Request: %s %s",
                request.method,
                request.url.path,
                extra={"request_id": request_id},
            )
            
            try:
                response = await call_next(request)
                logger.info(
                    "Response: %s %s - %s",
                    request.method,
                    request.url.path,
                    response.status_code,
                    extra={"request_id": request_id},
                )
                return response
                
            except Exception as exc:
                logger.exception(
                    "Unhandled exception in request",
                    extra={"request_id": request_id},
                )
                raise

    def _setup_routes(self) -> None:
        """Set up API routes."""
        @self.app.api_route("/health", methods=["GET", "HEAD"])
        async def health_check() -> Dict[str, str]:
            """Health check endpoint."""
            return {"status": "healthy"}

        @self.app.api_route("/.well-known/mcp", methods=["GET", "HEAD"])
        async def mcp_discovery() -> Dict[str, Any]:
            """MCP discovery endpoint."""
            return {
                "name": self.config.mcp.service_name,
                "version": self.config.mcp.service_version,
                "namespace": self.config.mcp.namespace,
                "methods": self.config.mcp.methods,
            }

        @self.app.post(f"/{self.config.mcp.namespace}/evaluate")
        async def evaluate_expression(request: Request) -> Dict[str, Any]:
            """Evaluate a mathematical expression."""
            data = await request.json()
            expression = data.get("expression")
            
            if not expression:
                raise MCPError(
                    message="Expression is required",
                    code="missing_expression",
                    status_code=400,
                )
            
            # TODO: Implement actual expression evaluation
            # For now, just return a placeholder
            return {"result": "evaluation_result_placeholder"}

    async def start(self) -> None:
        """Start the MCP server."""
        import uvicorn
        
        config = uvicorn.Config(
            app=self.app,
            host=self.config.server.host,
            port=self.config.server.port,
            log_level=self.config.server.log_level.lower(),
            reload=self.config.server.reload,
        )
        
        server = uvicorn.Server(config)
        logger.info("Starting MCP server on %s:%s", self.config.server.host, self.config.server.port)
        
        try:
            await server.serve()
        except asyncio.CancelledError:
            logger.info("Shutting down MCP server")
        except Exception as e:
            logger.exception("Error in MCP server")
            raise

    async def stop(self) -> None:
        """Stop the MCP server."""
        # Add any cleanup code here
        pass
