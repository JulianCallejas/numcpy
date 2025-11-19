"""Tests for the health check endpoint."""
import pytest
from fastapi.testclient import TestClient

from tests.utils.mcp_test_utils import assert_mcp_response


class TestHealthCheck:
    """Tests for the health check endpoint."""

    def test_health_check(self, test_client: TestClient):
        """Test that the health check endpoint returns a healthy status."""
        response = test_client.get("/health")
        assert_mcp_response(
            response,
            expected_status=200,
            expected_data={"status": "healthy"},
        )

    def test_health_check_head(self, test_client: TestClient):
        """Test that HEAD requests to the health check endpoint work."""
        response = test_client.head("/health")
        assert response.status_code == 200
        assert response.content == b""  # HEAD responses should have no body
