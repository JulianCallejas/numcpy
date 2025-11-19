"""Test utilities for MCP server testing."""
import json
from typing import Any, Dict, Optional

from fastapi.testclient import TestClient


def assert_mcp_response(
    response, 
    expected_status: int = 200, 
    expected_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Assert that the response matches the expected MCP format.
    
    Args:
        response: TestClient response object
        expected_status: Expected HTTP status code
        expected_data: Expected response data (partial match)
        
    Returns:
        Parsed response data
    """
    assert response.status_code == expected_status
    
    try:
        data = response.json()
    except json.JSONDecodeError as e:
        assert False, f"Response is not valid JSON: {response.text}"
    
    if expected_data is not None:
        for key, value in expected_data.items():
            assert key in data, f"Expected key '{key}' not found in response"
            assert data[key] == value, f"Expected {key}={value}, got {key}={data[key]}"
    
    return data


def assert_mcp_error(
    response, 
    expected_status: int = 400, 
    expected_code: Optional[str] = None,
    expected_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Assert that the response is an MCP error.
    
    Args:
        response: TestClient response object
        expected_status: Expected HTTP status code
        expected_code: Expected error code (if any)
        expected_message: Expected error message (if any)
        
    Returns:
        Parsed error response
    """
    assert response.status_code == expected_status
    
    try:
        data = response.json()
    except json.JSONDecodeError as e:
        assert False, f"Error response is not valid JSON: {response.text}"
    
    assert "error" in data, "Response does not contain 'error' field"
    error = data["error"]
    
    if expected_code is not None:
        assert "code" in error, "Error response does not contain 'code' field"
        assert error["code"] == expected_code, \
            f"Expected error code '{expected_code}', got '{error['code']}'"
    
    if expected_message is not None:
        assert "message" in error, "Error response does not contain 'message' field"
        assert expected_message.lower() in error["message"].lower(), \
            f"Expected message containing '{expected_message}', got '{error['message']}'"
    
    return data


def mcp_request(
    client: TestClient,
    method: str,
    endpoint: str,
    data: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    **kwargs,
):
    """Make an MCP request with proper headers and error handling.
    
    Args:
        client: TestClient instance
        method: HTTP method (get, post, etc.)
        endpoint: API endpoint
        data: Request data (for POST/PUT)
        headers: Additional headers
        **kwargs: Additional arguments to pass to the request method
        
    Returns:
        Response object
    """
    headers = headers or {}
    headers.setdefault("Content-Type", "application/json")
    headers.setdefault("Accept", "application/json")
    
    method = method.lower()
    request_method = getattr(client, method)
    
    if data is not None:
        kwargs["json"] = data
    
    return request_method(endpoint, headers=headers, **kwargs)
