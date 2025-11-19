# NumPy Calculation Engine (MCP Server)

A secure and efficient calculation engine using NumPy, exposed as an MCP (Model-Controller-Presenter) server.

## Features

- Secure expression evaluation with whitelisted operations
- MCP protocol implementation for service discovery and communication
- Support for NumPy's mathematical functions and array operations
- Type-safe request/response handling with Pydantic

## Installation

```bash
# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\activate  # On Windows

# Install the package in development mode
pip install -e ".[dev]"
```

## Development Setup

1. Clone the repository
2. Set up the development environment as shown above
3. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

## Running Tests

```bash
pytest
```

## License

MIT
