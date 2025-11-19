"""Tests for the expression evaluation endpoint."""
import pytest
from fastapi.testclient import TestClient

from tests.utils.mcp_test_utils import (
    assert_mcp_response,
    assert_mcp_error,
    mcp_request,
)


class TestEvaluateExpression:
    """Tests for the expression evaluation endpoint."""

    def test_evaluate_missing_expression(self, test_client: TestClient):
        """Test that a missing expression returns an error."""
        response = mcp_request(
            test_client,
            "post",
            "/numcpy/evaluate",
            data={},  # Missing expression
        )
        
        assert_mcp_error(
            response,
            expected_status=400,
            expected_code="missing_expression",
            expected_message="Expression is required",
        )

    @pytest.mark.skip(reason="Expression evaluation not yet implemented")
    def test_evaluate_valid_expression(self, test_client: TestClient):
        """Test that a valid expression is evaluated correctly."""
        response = mcp_request(
            test_client,
            "post",
            "/numcpy/evaluate",
            data={"expression": "2 + 2"},
        )
        
        assert_mcp_response(
            response,
            expected_status=200,
            expected_data={"result": 4},
        )

    @pytest.mark.skip(reason="Expression validation not yet implemented")
    def test_evaluate_invalid_expression(self, test_client: TestClient):
        """Test that an invalid expression returns an error."""
        response = mcp_request(
            test_client,
            "post",
            "/numcpy/evaluate",
            data={"expression": "2 + "},  # Invalid expression
        )
        
        assert_mcp_error(
            response,
            expected_status=422,
            expected_code="validation_error",
            expected_message="invalid expression",
        )
