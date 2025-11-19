# NumPy Calculation Engine (nmcp)

## Overview
This project must be a MCP (Model Context Protocol) server that provides secure numerical computation capabilities.

A secure, high-performance computation server that provides validated, sandboxed access to NumPy's mathematical functions. The server acts as a safe execution environment for numerical computations, preventing malicious or resource-intensive operations while maintaining the full power of NumPy's mathematical capabilities.

## Core Features

### 1. Expression Evaluation
- **Text Expression Mode**: Evaluate mathematical expressions as strings (e.g., `3 * numcpy.sin(0.5) + numcpy.sqrt(9)`)
- **Structured JSON Mode**: Direct function calls with explicit arguments
- **Operation Tree Generation**: Detailed breakdown of expression evaluation

### 2. Security
- AST-based parsing with strict node validation
- Function whitelisting with `numcpy.` prefix
- Array size limitations to prevent memory exhaustion
- No arbitrary code execution

### 3. Performance
- Efficient AST parsing and validation
- Asynchronous request handling
- Configurable resource limits

## Technical Specifications

### Input Modes
1. **Text Expression**
   ```
   "3 * nmcp.sin(0.5) + nmcp.sqrt(9)"
   ```

2. **Structured JSON**
   ```json
   {
     "operation": "numcpy.sin",
     "args": [0.5]
   }
   ```

### Output Format
```json
{
  "executed": [
    {
      "function": "numcpy.sin",
      "args": [0.5],
      "result": 0.4794255386
    },
    {
      "operation_tree": {
        "type": "BinOp",
        "operator": "Add",
        "left": {"call": "numcpy.sin(0.5)"},
        "right": {"call": "numcpy.sqrt(9)"}
      }
    }
  ],
  "final_result": 4.4382766158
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

## Constraints

### 1. Security Constraints
- No `eval()` or arbitrary code execution
- Only whitelisted NumPy functions allowed
- Strict AST validation
- No access to Python internals

### 2. Resource Constraints
- Maximum array size: 100,000 elements (configurable)
- Memory usage limits
- Timeout for long-running operations

### 3. Interface Constraints
- All functions must be prefixed with `nmcp.`
- Only supported AST nodes allowed
- Deterministic results required
- No side effects between requests

## Dependencies
- Python 3.9+
- Mcp
- NumPy
- Pydantic

## Error Types
- `ValidationError`: Invalid expression or node type
- `FunctionNotAllowed`: Unauthorized function call
- `ArrayLimitExceeded`: Array size exceeds limit
- `EvaluationError`: Error during expression evaluation
- `ParseError`: Invalid expression syntax
