"""Main entry point for the NumPy MCP server."""
import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from .config import load_config
from .server import MCPServer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="NumPy MCP Server")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--host",
        type=str,
        help="Host to bind the server to"
    )
    parser.add_argument(
        "--port",
        type=int,
        help="Port to bind the server to"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    return parser.parse_args()


def setup_logging(level: str = "info"):
    """Configure logging."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


async def run_server(config):
    """Run the MCP server with the given configuration."""
    server = MCPServer(config)
    
    # Handle graceful shutdown
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    
    def signal_handler():
        logger.info("Shutdown signal received, stopping server...")
        stop_event.set()
    
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)
    
    try:
        # Start the server
        server_task = asyncio.create_task(server.start())
        
        # Wait for stop event
        await stop_event.wait()
        
        # Stop the server
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass
            
        await server.stop()
        
    except Exception as e:
        logger.exception("Error in server")
        return 1
    
    return 0


def main():
    """Main entry point for the MCP server."""
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.host:
        config.server.host = args.host
    if args.port:
        config.server.port = args.port
    if args.debug:
        config.server.debug = True
        config.server.log_level = "debug"
    
    # Setup logging
    setup_logging(config.server.log_level)
    logger = logging.getLogger(__name__)
    
    # Log configuration
    logger.info("Starting NumPy MCP Server")
    logger.info("Configuration: %s", config.dict())
    
    # Run the server
    try:
        return asyncio.run(run_server(config))
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
        return 0
    except Exception as e:
        logger.exception("Failed to start server")
        return 1


if __name__ == "__main__":
    sys.exit(main())
