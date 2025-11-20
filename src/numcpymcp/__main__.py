"""Main entry point for the NuMCPy NumPy MCP server."""
import argparse
import asyncio
import logging
import platform
import signal
import sys
from typing import Optional, Set

from .config import load_config
from .server import MCPServer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="NuMCPy NumPy MCP Server")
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


class ServerRunner:
    """Cross-platform server runner with proper signal handling."""
    
    def __init__(self, config):
        self.config = config
        self.server = MCPServer(config)
        self.stop_event = asyncio.Event()
        self.tasks: Set[asyncio.Task] = set()
        self.original_signal_handlers = {}
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.logger = logging.getLogger(__name__)
        
    def _signal_handler(self, signame: str) -> None:
        """Handle OS signals for graceful shutdown."""
        logger.info(f"Received {signame} signal, shutting down...")
        self.stop_event.set()
        
    async def _monitor_signals(self) -> None:
        """Monitor for signals or stop events."""
        while not self.stop_event.is_set():
            await asyncio.sleep(0.1)
        
    async def _run_server(self) -> None:
        """Run the server until stopped."""
        try:
            await self.server.start()
            await self.stop_event.wait()
        except asyncio.CancelledError:
            logger.info("Server task cancelled")
        except Exception as e:
            logger.exception("Error in server")
            raise
        finally:
            await self.server.stop()
    
    async def run(self) -> int:
        """Run the server with proper signal handling."""
        self.loop = asyncio.get_running_loop()
        
        # Set up signal handlers based on platform
        if platform.system() == 'Windows':
            # Windows signal handling
            self.logger.info("Running on Windows - using alternative signal handling")
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    self.loop.add_signal_handler(sig, lambda s=sig: self._signal_handler(s.name))
                except (NotImplementedError, RuntimeError) as e:
                    self.logger.warning("Could not add signal handler for %s: %s", sig.name, str(e))
        else:
            # Unix signal handling
            for sig in (signal.SIGINT, signal.SIGTERM):
                self.original_signal_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda s, f: self._signal_handler(signal.Signals(s).name))
        
        # Create tasks
        server_task = asyncio.create_task(self._run_server())
        signal_task = asyncio.create_task(self._monitor_signals())
        self.tasks.update({server_task, signal_task})
        
        try:
            # Wait for the first task to complete
            done, pending = await asyncio.wait(
                self.tasks, return_when=asyncio.FIRST_COMPLETED
            )
            
            # Cancel all running tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                    
        except Exception as e:
            logger.exception("Unexpected error in server runner")
            return 1
            
        return 0
        
    def __del__(self):
        """Clean up signal handlers."""
        if platform.system() != 'Windows' and hasattr(self, 'original_signal_handlers'):
            for sig, handler in self.original_signal_handlers.items():
                if callable(handler):
                    signal.signal(sig, handler)


async def run_server(config):
    """Run the server with the given configuration."""
    runner = ServerRunner(config)
    return await runner.run()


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
    logger.info("Starting NuMCPy - NumPy MCP Server")
    logger.info("Configuration: %s", config.model_dump())
    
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
