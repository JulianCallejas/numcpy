"""
Security logging for the MCP server.

This module provides security-related logging functionality to track
potential security events and violations.
"""
import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import Request

class SecurityLogger:
    """Security logger for tracking security-related events."""
    
    def __init__(self, logger_name: str = "security"):
        """Initialize the security logger.
        
        Args:
            logger_name: Name of the logger to use
        """
        self.logger = logging.getLogger(logger_name)
        
    def log_security_event(
        self,
        event_type: str,
        request: Optional[Request] = None,
        details: Optional[Dict[str, Any]] = None,
        severity: str = "INFO"
    ) -> None:
        """Log a security-related event.
        
        Args:
            event_type: Type of security event (e.g., 'rate_limit_exceeded', 'validation_failed')
            request: The FastAPI request object (optional)
            details: Additional details about the event
            severity: Log level (INFO, WARNING, ERROR, CRITICAL)
        """
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "event_type": event_type,
            "severity": severity,
            "details": details or {}
        }
        
        if request:
            log_data.update({
                "client_ip": request.client.host if request.client else None,
                "method": request.method,
                "url": str(request.url),
                "user_agent": request.headers.get("user-agent"),
            })
        
        log_message = json.dumps(log_data, ensure_ascii=False)
        
        # Log with appropriate severity level
        log_level = getattr(logging, severity.upper(), logging.INFO)
        self.logger.log(log_level, log_message)
        
    def log_validation_failure(
        self,
        request: Request,
        error_message: str,
        expression: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log a validation failure event.
        
        Args:
            request: The FastAPI request object
            error_message: The validation error message
            expression: The expression that failed validation (if any)
            variables: The variables used in the expression (if any)
        """
        details = {
            "error": error_message,
            "expression": expression,
            "has_variables": bool(variables)
        }
        
        # Sanitize variables to prevent logging sensitive data
        if variables:
            details["variable_count"] = len(variables)
            details["variable_keys"] = list(variables.keys())
        
        self.log_security_event(
            event_type="validation_failure",
            request=request,
            details=details,
            severity="WARNING"
        )
    
    def log_rate_limit_exceeded(self, request: Request, client_ip: str) -> None:
        """Log a rate limit exceeded event.
        
        Args:
            request: The FastAPI request object
            client_ip: The client IP that exceeded the rate limit
        """
        self.log_security_event(
            event_type="rate_limit_exceeded",
            request=request,
            details={
                "client_ip": client_ip,
                "path": request.url.path,
                "method": request.method
            },
            severity="WARNING"
        )
