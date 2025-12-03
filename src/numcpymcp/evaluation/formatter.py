"""
Result formatting for the MCP evaluation engine.

This module provides functions for formatting evaluation results and errors
in a consistent way according to the MCP specification.
"""

import json
import math
from decimal import Decimal
from typing import Any, Dict, Optional, Union

try:
    import orjson
    HAS_ORJSON = True
except ImportError:
    HAS_ORJSON = False

import numpy as np

# Type aliases
JSONType = Union[Dict[str, Any], list, str, int, float, bool, None]

class MCPEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles NumPy types and other non-standard types."""
    
    def default(self, obj: Any) -> Any:
        """Convert non-standard types to JSON-serializable types."""
        # Handle NumPy types
        if isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64,
                          np.uint8, np.uint16, np.uint32, np.uint64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
            # Handle special floating-point values
            if math.isnan(obj):
                return 'NaN'
            if math.isinf(obj):
                return 'Infinity' if obj > 0 else '-Infinity'
            return float(obj)
        if isinstance(obj, (np.bool_)):
            return bool(obj)
        if isinstance(obj, (np.ndarray)):
            return obj.tolist()
            
        # Handle Decimal
        if isinstance(obj, Decimal):
            return float(obj)
            
        # Handle sets
        if isinstance(obj, (set, frozenset)):
            return list(obj)
            
        # Let the base class handle it or raise TypeError
        return super().default(obj)


def format_result(result: Any) -> Dict[str, Any]:
    """
    Format an evaluation result for MCP response.
    
    Args:
        result: The result to format.
        
    Returns:
        A dictionary with the formatted result.
    """
    from .validator import get_array_info  # Avoid circular import
    
    # Get array information if this is an array-like object
    array_info = get_array_info(result)
    
    # Handle different result types
    if array_info['type'] == 'array':
        # For arrays, include metadata and a preview of the data
        preview = None
        if array_info['size'] > 0:
            # Create a preview with a limited number of elements
            max_preview = 10
            if array_info['size'] <= max_preview:
                preview = result
            else:
                # For large arrays, take first few and last few elements
                if len(array_info['shape']) == 1:
                    preview = np.concatenate([
                        np.asarray(result)[:max_preview // 2],
                        np.asarray(result)[-max_preview // 2:]
                    ]).tolist()
                else:
                    # For multi-dimensional arrays, just take a slice
                    preview = np.asarray(result).flat[:max_preview].tolist()
        
        return {
            'type': 'array',
            'data': preview,
            'metadata': array_info,
            'size': array_info['size'],
            'preview': True if array_info['size'] > max_preview else False,
        }
    
    elif array_info['type'] == 'null':
        return {'type': 'null', 'value': None}
    
    elif array_info['is_numeric']:
        # For numeric types, include type and value
        return {
            'type': 'number',
            'value': float(result) if array_info['is_float'] else int(result),
            'is_float': array_info['is_float'],
            'is_integer': array_info['is_integer']
        }
    
    elif array_info['is_bool']:
        return {'type': 'boolean', 'value': bool(result)}
    
    elif isinstance(result, str):
        return {'type': 'string', 'value': str(result)}
    
    elif result is None:
        return {'type': 'null', 'value': None}
    
    # Default case - try to serialize as JSON
    try:
        # Try to convert to a Python native type first
        if hasattr(result, 'tolist'):
            result = result.tolist()
        elif hasattr(result, 'item'):
            result = result.item()
            
        # Now try to serialize
        json.dumps(result, cls=MCPEncoder)
        return {'type': 'object', 'value': result}
    except (TypeError, OverflowError):
        # If serialization fails, return a string representation
        return {'type': 'string', 'value': str(result)}


def format_error(
    error: Exception,
    default_code: int = -32000,
    default_message: str = "Internal error"
) -> Dict[str, Any]:
    """
    Format an error for MCP response.
    
    Args:
        error: The exception to format.
        default_code: Default error code if none is specified.
        default_message: Default error message if none is specified.
        
    Returns:
        A dictionary with error information.
    """
    error_info = {
        'code': getattr(error, 'code', default_code),
        'message': str(error) or default_message,
        'type': error.__class__.__name__,
    }
    
    # Add additional error information if available
    if hasattr(error, 'data'):
        error_info['data'] = getattr(error, 'data')
    
    # Add traceback for debugging (in non-production environments)
    if hasattr(error, '__traceback__') and __debug__:
        import traceback
        error_info['traceback'] = traceback.format_tb(error.__traceback__)
    
    return error_info


def to_json_serializable(value: Any) -> JSONType:
    """
    Convert a value to a JSON-serializable format.
    
    Args:
        value: The value to convert.
        
    Returns:
        A JSON-serializable version of the value.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    
    if isinstance(value, (list, tuple)):
        return [to_json_serializable(v) for v in value]
    
    if isinstance(value, dict):
        return {str(k): to_json_serializable(v) for k, v in value.items()}
    
    # Handle NumPy types
    if hasattr(value, 'item'):
        return to_json_serializable(value.item())
    
    if hasattr(value, 'tolist'):
        return to_json_serializable(value.tolist())
    
    # Handle Decimal
    if isinstance(value, Decimal):
        return float(value)
    
    # Last resort: convert to string
    return str(value)


def fast_dumps(obj: Any) -> bytes:
    """
    Serialize object to JSON bytes using the fastest available method.
    
    Args:
        obj: Object to serialize.
        
    Returns:
        JSON bytes.
    """
    if HAS_ORJSON:
        return orjson.dumps(
            obj,
            option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS
        )
    return json.dumps(obj, cls=MCPEncoder).encode('utf-8')
