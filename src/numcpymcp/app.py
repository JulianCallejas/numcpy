"""
FastAPI application instance for the NumPy MCP server.
This module provides the main FastAPI application instance.
"""
from .server import MCPServer

# Create an instance of the MCP server
mcp_server = MCPServer()

# Expose the FastAPI app instance as 'app' for ASGI servers
app = mcp_server.app
