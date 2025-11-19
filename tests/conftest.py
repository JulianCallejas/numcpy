"""Pytest configuration and fixtures for testing the MCP server."""
import asyncio
import os
from pathlib import Path
from typing import AsyncGenerator, Generator

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from numcpymcp.config import Config, load_config
from numcpymcp.server import MCPServer


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    ""
    Create an instance of the default event loop for the test session.
    """
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def test_config() -> Config:
    """Load test configuration."""
    # You can create a test-specific config file if needed
    test_config_path = Path(__file__).parent / "test_config.yaml"
    return load_config(str(test_config_path) if test_config_path.exists() else None)


@pytest_asyncio.fixture(scope="function")
async def mcp_server(test_config: Config) -> AsyncGenerator[MCPServer, None]:
    """Create and start an MCP server for testing."""
    # Configure test-specific settings
    test_config.server.port = 0  # Use random port
    test_config.server.debug = True
    test_config.server.log_level = "debug"
    
    server = MCPServer(test_config)
    
    # Start server in background
    server_task = asyncio.create_task(server.start())
    
    # Give server time to start
    await asyncio.sleep(0.1)
    
    try:
        yield server
    finally:
        # Cleanup
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass


@pytest.fixture
def test_client(mcp_server: MCPServer) -> TestClient:
    """Create a test client for the MCP server."""
    return TestClient(mcp_server.app)


@pytest.fixture
def test_app(mcp_server: MCPServer) -> MCPServer:
    """Get the FastAPI app instance from the MCP server."""
    return mcp_server.app
