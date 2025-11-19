"""Tests for the MCP discovery endpoint."""
from fastapi.testclient import TestClient

from tests.utils.mcp_test_utils import assert_mcp_response, mcp_request


class TestMCPDiscovery:
    """Tests for the MCP discovery endpoint."""

    def test_mcp_discovery(self, test_client: TestClient, test_config):
        """Test that the MCP discovery endpoint returns the correct service info."""
        response = mcp_request(test_client, "get", "/.well-known/mcp")
        
        assert_mcp_response(
            response,
            expected_status=200,
            expected_data={
                "name": test_config.mcp.service_name,
                "version": test_config.mcp.service_version,
                "namespace": test_config.mcp.namespace,
            },
        )
        
        # Verify that the methods list is present and contains expected methods
        data = response.json()
        assert "methods" in data
        assert isinstance(data["methods"], list)
        assert len(data["methods"]) > 0
        assert "evaluate" in data["methods"]

    def test_mcp_discovery_head(self, test_client: TestClient):
        """Test that HEAD requests to the discovery endpoint work."""
        response = mcp_request(test_client, "head", "/.well-known/mcp")
        assert response.status_code == 200
        assert response.content == b""  # HEAD responses should have no body
