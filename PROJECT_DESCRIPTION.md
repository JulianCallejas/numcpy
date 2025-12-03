# NumPy Calculation Engine (numcpy)

## Overview
A secure, high-performance MCP (Model Context Protocol) server that provides validated, sandboxed access to NumPy's mathematical functions. The server acts as a safe execution environment for numerical computations, preventing malicious or resource-intensive operations while maintaining the full power of NumPy's mathematical capabilities.

## Key Features

### 1. Core Functionality
- **Expression Evaluation**: Support for mathematical expressions with NumPy functions
- **Structured JSON API**: Clean, well-documented API endpoints
- **Batch Processing**: Execute multiple operations in a single request
- **Function Discovery**: List all available functions with documentation

### 2. Security
- **Sandboxed Execution**: Isolated environment for safe computation
- **Input Validation**: Strict validation of all inputs
- **Rate Limiting**: Protection against abuse and DoS attacks
- **Secure Defaults**: Safe configuration out of the box

## API Endpoints

### 1. Expression Evaluation (`/evaluate`)
- **Text Expression Mode**: Evaluate mathematical expressions as strings
  ```json
  {
    "expression": "3 * numcpy.sin(0.5) + numcpy.sqrt(9)",
    "variables": {"x": 2.5},
    "include_tree": true,
    "profile": false
  }
  ```

### 2. Batch Execution (`/execute`)
- Execute multiple operations in a single request
- Reference results from previous operations using `$ref`
- Shared context across operations
- Detailed error reporting for each operation

### 3. Function Discovery (`/list_functions`)
- List all available functions
- Filter by category (builtins, math, numpy)
- Search by function name
- Get detailed function information

### 4. Server Configuration (`/get_config`)
- View server settings and limits
- Check service version and capabilities
- Verify security settings

## Technical Specifications

### Input Format
1. **Expression Evaluation**
   ```json
   {
     "jsonrpc": "2.0",
     "method": "evaluate",
     "params": {
       "expression": "3 * numcpy.sin(0.5) + numcpy.sqrt(9)",
       "variables": {"x": 2.5},
       "include_tree": true,
       "profile": false
     },
     "id": "request-123"
   }
   ```

2. **Batch Execution**
   ```json
   {
     "jsonrpc": "2.0",
     "method": "execute",
     "params": {
       "operations": [
         {
           "id": "op1",
           "expression": "numcpy.array([1, 2, 3])"
         },
         {
           "id": "op2",
           "expression": "numcpy.sum($ref.op1) * 2"
         }
       ]
     },
     "id": "batch-request-456"
   }
   ```

### Response Format

1. **Successful Evaluation**
   ```json
   {
     "jsonrpc": "2.0",
     "result": {
       "success": true,
       "result": 4.4382766158,
       "metadata": {
         "type": "float",
         "evaluated": true
       }
     },
     "id": "request-123"
   }
   ```

2. **Error Response**
   ```json
   {
     "jsonrpc": "2.0",
     "error": {
       "code": -32602,
       "message": "Invalid parameters",
       "data": {
         "type": "ValidationError",
         "details": "Invalid expression syntax"
       }
     },
     "id": "request-123"
   }
   ```

### Error Handling
All errors follow the structure:
```json
{
  "error": {
    "type": "ErrorType",
    "message": "Human-readable description"
  }
}
```

## Configuration

### Server Configuration
```python
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    log_level: str = "info"
    workers: int = 1
```

### Security Settings
- **Rate Limiting**: Configurable rate limits for API endpoints
- **CORS**: Configurable CORS settings
- **Request Validation**: Strict input validation for all endpoints
- **Error Handling**: Comprehensive error responses with appropriate HTTP status codes

### Resource Limits
- **Max Array Size**: 1,000,000 elements (configurable)
- **Max Recursion Depth**: 10 levels (configurable)
- **Request Timeout**: 30 seconds (configurable)
- **Max Operations per Batch**: 50 operations
- **Max Expression Length**: 10,000 characters

## Dependencies
- Python 3.9+
- FastAPI
- Pydantic v2+
- NumPy
- uvicorn
- python-multipart
- python-jose[cryptography]
- passlib[bcrypt]

## Development

### Setup
```bash
# Install dependencies
pip install -r requirements-dev.txt

# Run tests
pytest

# Start development server
uvicorn numcpymcp.server:app --reload
```

### Testing
```bash
# Run unit tests
pytest tests/

# Run with coverage
pytest --cov=numcpymcp tests/

# Run type checking
mypy numcpymcp/
```

## Deployment

### Production
```bash
# Build Docker image
docker build -t numcpy .

# Run container
docker run -d -p 8000:8000 numcpy
```

### Environment Variables
- `NUMCPY_HOST`: Server host (default: 0.0.0.0)
- `NUMCPY_PORT`: Server port (default: 8000)
- `NUMCPY_DEBUG`: Enable debug mode (default: false)
- `NUMCPY_LOG_LEVEL`: Logging level (default: info)
- `NUMCPY_MAX_ARRAY_SIZE`: Maximum array size (default: 1000000)
- `NUMCPY_MAX_RECURSION_DEPTH`: Maximum recursion depth (default: 10)
- `NUMCPY_TIMEOUT`: Request timeout in seconds (default: 30)

## Error Types
- `ValidationError`: Invalid expression or node type
- `FunctionNotAllowed`: Unauthorized function call
- `ArrayLimitExceeded`: Array size exceeds limit
- `EvaluationError`: Error during expression evaluation
- `ParseError`: Invalid expression syntax
