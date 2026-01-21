"""
Array validation utilities for the MCP evaluation engine.

This module provides functions for validating array sizes and shapes
in the MCP evaluation context.
"""

from typing import Any, Optional, Tuple, Union

import numpy as np


class ArraySizeError(ValueError):
    """Exception raised when an array exceeds size limits."""
    
    def __init__(self, size: int, max_size: int, message: Optional[str] = None):
        self.size = size
        self.max_size = max_size
        self.message = message or f"Array size {size} exceeds maximum allowed size {max_size}"
        super().__init__(self.message)


def validate_array_sizes(
    array: Any,
    max_size: int = 1_000_000,  # 1M elements by default
    max_dim: int = 8,  # Maximum number of dimensions
) -> None:
    """
    Validate that an array's size is within allowed limits.
    
    Args:
        array: The array to validate. Can be a NumPy array, list, or any sequence.
        max_size: Maximum allowed total number of elements in the array.
        max_dim: Maximum allowed number of dimensions.
        
    Raises:
        ArraySizeError: If the array exceeds size or dimension limits.
        TypeError: If the input is not a valid array-like object.
    """
    if array is None:
        return
        
    try:
        # Convert to NumPy array if it isn't already
        if not isinstance(array, np.ndarray):
            array = np.asarray(array)
            
        # Check number of dimensions
        if array.ndim > max_dim:
            raise ArraySizeError(
                array.ndim,
                max_dim,
                f"Array has {array.ndim} dimensions, which exceeds the maximum allowed {max_dim}"
            )
            
        # Check total size
        size = array.size
        if size > max_size:
            raise ArraySizeError(size, max_size)
            
    except Exception as e:
        if isinstance(e, ArraySizeError):
            raise
        raise TypeError(f"Invalid array-like object: {e}") from e


def validate_array_shapes(
    *arrays: Any,
    broadcast_ok: bool = True,
    max_size: int = 1_000_000,
) -> Tuple[Tuple[int, ...], ...]:
    """
    Validate that multiple arrays have compatible shapes.
    
    Args:
        *arrays: Arrays to validate.
        broadcast_ok: If True, allow broadcasting between arrays.
        max_size: Maximum allowed total number of elements in any array.
        
    Returns:
        A tuple of the shapes of the input arrays.
        
    Raises:
        ValueError: If shapes are incompatible or exceed size limits.
        TypeError: If any input is not a valid array-like object.
    """
    if not arrays:
        return ()
        
    # Convert to NumPy arrays and validate sizes
    np_arrays = []
    shapes = []
    
    for arr in arrays:
        if arr is None:
            raise ValueError("None is not a valid array")
            
        np_arr = np.asarray(arr)
        validate_array_sizes(np_arr, max_size=max_size)
        
        np_arrays.append(np_arr)
        shapes.append(np_arr.shape)
    
    # Check shape compatibility
    if len(arrays) > 1 and not broadcast_ok:
        first_shape = shapes[0]
        for i, shape in enumerate(shapes[1:], 1):
            if shape != first_shape:
                raise ValueError(
                    f"Shape mismatch: array 0 has shape {first_shape}, "
                    f"array {i} has shape {shape}"
                )
    
    return tuple(shapes)


def get_array_info(array: Any) -> dict:
    """
    Get information about an array in a format suitable for MCP responses.
    
    Args:
        array: The array to analyze.
        
    Returns:
        A dictionary containing array metadata.
    """
    if array is None:
        return {
            'type': 'null',
            'shape': None,
            'size': 0,
            'dtype': None,
            'is_numeric': False,
            'is_float': False,
            'is_integer': False,
            'is_bool': False,
            'is_complex': False,
            'min': None,
            'max': None,
            'mean': None,
            'std': None,
        }
        
    try:
        np_array = np.asarray(array)
        
        # Basic type information
        dtype = str(np_array.dtype)
        is_numeric = np.issubdtype(np_array.dtype, np.number)
        is_float = np.issubdtype(np_array.dtype, np.floating)
        is_integer = np.issubdtype(np_array.dtype, np.integer)
        is_bool = np.issubdtype(np_array.dtype, np.bool_)
        is_complex = np.issubdtype(np_array.dtype, np.complexfloating)
        
        # Calculate statistics if the array is numeric and not empty
        min_val = None
        max_val = None
        mean_val = None
        std_val = None
        
        if is_numeric and np_array.size > 0:
            try:
                min_val = float(np.nanmin(np_array))
                max_val = float(np.nanmax(np_array))
                mean_val = float(np.nanmean(np_array))
                std_val = float(np.nanstd(np_array))
            except (TypeError, ValueError):
                # Handle cases where calculations fail (e.g., complex numbers)
                pass
        
        return {
            'type': 'array',
            'shape': np_array.shape,
            'size': int(np_array.size),
            'dtype': dtype,
            'is_numeric': bool(is_numeric),
            'is_float': bool(is_float),
            'is_integer': bool(is_integer),
            'is_bool': bool(is_bool),
            'is_complex': bool(is_complex),
            'min': min_val,
            'max': max_val,
            'mean': mean_val,
            'std': std_val,
        }
        
    except Exception as e:
        # Fallback for non-array values
        return {
            'type': type(array).__name__,
            'value': str(array),
            'size': 1,
            'is_numeric': isinstance(array, (int, float, bool)),
        }
