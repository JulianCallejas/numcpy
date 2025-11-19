"""Main entry point for the NumPy MCP server."""
import argparse
import logging
from pathlib import Path

from .config import load_config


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
    
    # TODO: Initialize and start MCP server
    logger.info("MCP server starting on %s:%s", config.server.host, config.server.port)


if __name__ == "__main__":
    main()
