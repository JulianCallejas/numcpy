"""
Rate limiting middleware for the MCP server.

This module provides rate limiting functionality to prevent abuse of the API.
"""
import time
from collections import defaultdict
from typing import Dict, Optional, Tuple

from fastapi import Request, Response

class RateLimiter:
    """Rate limiter middleware to prevent API abuse."""
    
    def __init__(self, max_requests: int = 100, window: int = 60):
        """Initialize the rate limiter.
        
        Args:
            max_requests: Maximum number of requests allowed per window
            window: Time window in seconds
        """
        self.max_requests = max_requests
        self.window = window
        self.requests: Dict[str, list] = defaultdict(list)
        
    async def __call__(self, request: Request, call_next) -> Response:
        """Process the request and apply rate limiting."""
        client_ip = request.client.host if request.client else "unknown"
        
        # Skip rate limiting for health checks
        if request.url.path.endswith("/health"):
            return await call_next(request)
            
        # Get current timestamp
        current_time = time.time()
        
        # Remove old requests outside the current window
        self.requests[client_ip] = [
            t for t in self.requests[client_ip] 
            if current_time - t < self.window
        ]
        
        # Check if rate limit exceeded
        if len(self.requests[client_ip]) >= self.max_requests:
            return Response(
                status_code=429,
                content={
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": f"Rate limit exceeded. Maximum {self.max_requests} requests per {self.window} seconds."
                    }
                },
                media_type="application/json"
            )
            
        # Add current request timestamp
        self.requests[client_ip].append(current_time)
        
        # Process the request
        return await call_next(request)
