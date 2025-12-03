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


class LimitsConfig(BaseModel):
    """Resource limits configuration."""
    max_array_size: int = 1_000_000
    max_recursion_depth: int = 10
    timeout: float = 10.0


class CacheConfig(BaseModel):
    """Configuration for caching."""
    enabled: bool = Field(default=True, description="Enable caching")
    max_size: int = Field(default=1000, description="Maximum number of items in cache")
    ttl: int = Field(default=300, description="Time to live in seconds")


class SecurityConfig(BaseModel):
    """Configuration for security policies."""
    max_request_size_bytes: int = Field(default=1024 * 1024, description="Maximum request size in bytes (1MB)")
    allow_variables: bool = Field(default=True, description="Allow using variables in expressions")
    allowed_modules: list[str] = Field(default_factory=lambda: ["math", "numpy", "np"], description="List of allowed modules")
    max_requests_per_minute: int = Field(default=100, description="Maximum number of requests allowed per minute per client")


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
    limits: LimitsConfig = Field(default_factory=LimitsConfig, description="Resource limits")
    cache: CacheConfig = Field(default_factory=CacheConfig, description="Caching configuration")
    security: SecurityConfig = Field(default_factory=SecurityConfig, description="Security configuration")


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
