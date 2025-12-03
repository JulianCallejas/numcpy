# NumPy MCP Server - Guide

## Overview

NumPy MCP Server is a high-performance calculation engine that provides a JSON-RPC 2.0 interface for evaluating mathematical expressions and performing array operations using NumPy. It's designed to be used as a microservice in a distributed system.

## Table of Contents

- [Features](#features)
- [API Endpoints](#api-endpoints)
- [Request/Response Format](#requestresponse-format)
- [Authentication](#authentication)
- [Error Handling](#error-handling)
- [Rate Limiting](#rate-limiting)
- [Configuration](#configuration)
- [Examples](#examples)
- [Development](#development)

## Features

- Evaluate mathematical expressions with NumPy support
- Execute batch operations
- Comprehensive error handling and validation
- Rate limiting and request validation
- JSON-RPC 2.0 protocol support
- Built-in documentation and discovery
- Support for custom functions and variables
- Performance profiling capabilities

## API Endpoints

### 1. Health Check

- **Endpoint**: `GET /health`
- **Description**: Check if the server is running and healthy
- **Response**:
  ```json
  {
    "status": "healthy",
    "version": "1.0.0",
    "service": "numcpy",
    "timestamp": 1620000000.0,
    "requests_processed": 42
  }
  ```

### 2. Service Discovery

- **Endpoint**: `GET /.well-known/mcp`
- **Description**: Get information about the MCP service and its capabilities
- **Response**:
  ```json
  {
    "name": "numcpy",
    "version": "1.0.0",
    "namespace": "numcpy",
    "methods": {
      "evaluate": {
        "description": "Evaluate a mathematical expression",
        "params": {
          "expression": {"type": "string", "required": true},
          "variables": {"type": "object", "required": false},
          "include_tree": {"type": "boolean", "required": false, "default": true},
          "profile": {"type": "boolean", "required": false, "default": false},
          "details": {"type": "boolean", "required": false, "default": false, "description": "Include detailed metadata in response"}
        }
      },
      "execute": {
        "description": "Execute a structured JSON request with multiple expressions",
        "params": {
          "operations": {"type": "array", "required": true, "description": "List of operations to execute"},
          "context": {"type": "object", "required": false, "description": "Shared context for all operations"},
          "details": {"type": "boolean", "required": false, "default": false, "description": "Include detailed metadata in response for all operations"},
          "profile": {"type": "boolean", "required": false, "default": false, "description": "Enable performance profiling for all operations"}
        }
      },
      "list_functions": {
        "description": "List available mathematical functions"
      },
      "get_config": {
        "description": "Get server configuration"
      }
    },
    "capabilities": {
      "expressions": true,
      "batch_operations": true,
      "authentication": false,
      "rate_limiting": true
    }
  }
  ```

### 3. JSON-RPC 2.0 Endpoint

- **Endpoint**: `POST /numcpy/jsonrpc`
- **Content-Type**: `application/json`
- **Methods**:

#### 3.1 Evaluate Expression

- **Method**: `evaluate`
- **Description**: Evaluate a mathematical expression
- **Parameters**:
  ```json
  {
    "expression": "sin(pi/2) + 2 * 3",
    "variables": {
      "x": 10,
      "y": [1, 2, 3]
    },
    "include_tree": true,
    "profile": false,
    "details": false
  }
  ```
  - `expression`: (string, required) The mathematical expression to evaluate
  - `variables`: (object, optional) Variables to use in the expression
  - `include_tree`: (boolean, default: true) Include operation tree in response
  - `profile`: (boolean, default: false) Enable performance profiling
  - `details`: (boolean, default: false) Include detailed metadata in response (e.g., execution time, expression, etc.)
- **Response (details: false)**:
  ```json
  {
    "result": 7.0,
    "success": true
  }
  ```

- **Response (details: true)**:
  ```json
  {
    "result": 7.0,
    "success": true,
    "expression": "sin(pi/2) + 2 * 3",
    "metadata": {
      "execution_time": 0.00123,
      "expression": "sin(pi/2) + 2 * 3",
      "operation_tree": {
        "operation": "add",
        "left": {
          "operation": "sin",
          "value": 1.5707963267948966
        },
        "right": {
          "operation": "multiply",
          "left": 2,
          "right": 3
        }
      },
      "evaluated_at": "2023-01-01T00:00:00Z"
    }
  }
  ```

  When `details` is `false` (default), the response includes only the essential data (result and success status). When `details` is `true`, additional metadata is included in the response.

#### 3.2 Execute Batch Operations with References

- **Method**: `execute`
- **Description**: Execute multiple operations in a single request with support for referencing results from previous operations
- **Parameters**:
  ```json
  {
    "operations": [
      {
        "id": "op1",
        "expression": "2 + 2"
      },
      {
        "expression": "result * 2",
        "variables": {
          "result": {"$ref": "op1"}
        }
      }
    ],
    "context": {
      "shared_var": 10
    },
    "details": false,
    "profile": false
  }
  ```
  - `operations`: (array, required) List of operations to execute
  - `context`: (object, optional) Shared context for all operations
  - `details`: (boolean, default: false) Include detailed metadata in response for all operations
  - `profile`: (boolean, default: false) Enable performance profiling for all operations

- **Response (details: false)**:
  ```json
  {
    "results": [
      {"id": "op1", "result": 4, "success": true},
      {"id": "op2", "result": 4, "success": true}
    ],
    "summary": {
      "total": 2,
      "successful": 2,
      "failed": 0
    }
  }
  ```

- **Response (details: true)**:
  ```json
  {
    "results": [
      {
        "id": "op1",
        "result": 4,
        "success": true,
        "expression": "2 + 2",
        "metadata": {
          "execution_time": 0.0005,
          "evaluated_at": "2023-01-01T00:00:00Z"
        }
      },
      {
        "id": "op2",
        "result": 8,
        "success": true,
        "expression": "result * 2",
        "variables": {
          "result": {"$ref": "op1"}
        },
        "metadata": {
          "execution_time": 0.0003,
          "evaluated_at": "2023-01-01T00:00:01Z",
          "resolved_references": ["op1"]
        }
      }
    ],
    "summary": {
      "total": 2,
      "successful": 2,
      "failed": 0,
      "total_execution_time": 0.0008
    }
  }
  ```

  When `details` is `true`, each operation's result includes additional metadata such as execution time and resolved references.

#### 3.3 List Available Functions

- **Method**: `list_functions`
- **Description**: List all available mathematical functions
- **Parameters**:
  ```json
  {
    "category": "numpy",
    "search": "sin"
  }
  ```
- **Response**:
  ```json
  {
    "categories": {
      "numpy": {
        "description": "NumPy array and mathematical functions",
        "functions": ["sin", "sinh", "arcsin", "arcsinh"]
      }
    },
    "total_count": 4
  }
  ```

## Request/Response Format

The server follows the JSON-RPC 2.0 specification for all API requests and responses.

### Request Format

```json
{
  "jsonrpc": "2.0",
  "method": "evaluate",
  "params": {
    "expression": "2 + 2"
  },
  "id": 1
}
```

### Response Format

#### Success
```json
{
  "jsonrpc": "2.0",
  "result": 4,
  "id": 1
}
```

#### Error
```json
{
  "jsonrpc": "2.0",
  "error": {
    "code": -32602,
    "message": "Invalid params",
    "data": {
      "details": "Expression cannot be empty"
    }
  },
  "id": 1
}
```

## Error Handling

The server returns standard JSON-RPC 2.0 error codes along with custom error messages:

| Code | Message | Description |
|------|---------|-------------|
| -32600 | Invalid Request | The JSON sent is not a valid Request object |
| -32601 | Method not found | The method does not exist / is not available |
| -32602 | Invalid params | Invalid method parameter(s) |
| -32603 | Internal error | Internal JSON-RPC error |
| -32000 to -32099 | Server error | Reserved for implementation-defined server-errors |

## Rate Limiting

The server implements rate limiting to prevent abuse. By default, it allows:
- 60 requests per minute per IP address
- Maximum request size: 1MB

## Configuration

Server configuration can be provided via a YAML file or environment variables. The default configuration includes:

```yaml
server:
  host: 0.0.0.0
  port: 8000
  log_level: info
  debug: false
  
security:
  max_requests_per_minute: 60
  max_request_size_bytes: 1048576  # 1MB
  
limits:
  max_array_size: 1000000
  max_recursion_depth: 50
  timeout: 30  # seconds

cache:
  enabled: true
  max_size: 1000
  ttl: 300  # seconds
```

## Examples

### Using cURL

```bash
# Evaluate expression
curl -X POST http://localhost:8000/numcpy/jsonrpc \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "evaluate",
    "params": {
      "expression": "sin(pi/2) + 2 * 3"
    },
    "id": 1
  }'

# List available functions
curl -X POST http://localhost:8000/numcpy/jsonrpc \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "method": "list_functions",
    "params": {"category": "numpy"},
    "id": 2
  }'
```

### Using Python

```python
import httpx
import json

def evaluate_expression(expression, variables=None):
    url = "http://localhost:8000/numcpy/jsonrpc"
    payload = {
        "jsonrpc": "2.0",
        "method": "evaluate",
        "params": {
            "expression": expression,
            "variables": variables or {}
        },
        "id": 1
    }
    
    response = httpx.post(url, json=payload)
    result = response.json()
    
    if "error" in result:
        raise Exception(f"Error: {result['error']['message']}")
    
    return result["result"]

# Example usage
result = evaluate_expression("sin(pi/4)")
print(f"Result: {result}")
```

## Development

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/numcpy.git
cd numcpy

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .[dev]
```

### Running the Server

```bash
# Development server with auto-reload
uvicorn numcpy.server:app --reload

# Production server
uvicorn numcpy.server:app --host 0.0.0.0 --port 8000
```

### Testing

```bash
# Run tests
pytest

# Run with coverage report
pytest --cov=numcpy --cov-report=term-missing
```

### Linting and Formatting

```bash
# Run linter
flake8 numcpy tests

# Format code
black .

# Sort imports
isort .
```

## License

MIT
