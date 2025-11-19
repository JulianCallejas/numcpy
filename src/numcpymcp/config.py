"""MCP server configuration module."""
from typing import Optional
from pathlib import Path
import yaml
from pydantic import BaseModel, Field


class ServerConfig(BaseModel):
    """MCP server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    log_level: str = "info"
    workers: int = 1
    reload: bool = False


class MCPConfig(BaseModel):
    """MCP service configuration."""
    service_name: str = "numcpy"
    service_version: str = "0.1.0"
    description: str = "NumPy-based calculation engine"
    namespace: str = "numcpy"
    methods: list[str] = Field(
        default_factory=lambda: ["evaluate", "execute", "list_functions", "get_config"]
    )


class Config(BaseModel):
    """Application configuration."""
    server: ServerConfig = Field(default_factory=ServerConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)


# Default configuration
DEFAULT_CONFIG = Config()


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or use defaults.
    
    Args:
        config_path: Path to configuration file (YAML format).
        
    Returns:
        Loaded configuration.
    """
    if not config_path:
        return DEFAULT_CONFIG
    
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f) or {}
    
    return Config(**config_data)
