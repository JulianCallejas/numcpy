"""
Test script for Phase 3 MCP Integration.

This script tests the MCP server methods to ensure they work correctly.
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from numcpymcp.server import MCPServer
from numcpymcp.config import Config


async def test_evaluate():
    """Test the evaluate method."""
    print("\n=== Testing evaluate method ===")
    
    server = MCPServer()
    
    # Test simple expression
    result = await server._handle_evaluate({
        "expression": "2 + 2"
    })
    print(f"Simple expression: {result}")
    assert result["success"], "Simple expression should succeed"
    # For scalars, the value is in the 'data' field (0-d array) or 'value' field
    result_value = result["result"].get("data") or result["result"].get("value")
    assert result_value == 4, f"2 + 2 should equal 4, got {result_value}"
    
    # Test with variables
    result = await server._handle_evaluate({
        "expression": "x * 2 + y",
        "variables": {"x": 5, "y": 3}
    })
    print(f"With variables: {result}")
    assert result["success"], "Expression with variables should succeed"
    result_value = result["result"].get("data") or result["result"].get("value")
    assert result_value == 13, f"5 * 2 + 3 should equal 13, got {result_value}"
    
    # Test NumPy expression
    result = await server._handle_evaluate({
        "expression": "np.sqrt(16)"
    })
    print(f"NumPy expression: {result}")
    assert result["success"], "NumPy expression should succeed"
    result_value = result["result"].get("data") or result["result"].get("value")
    assert abs(result_value - 4.0) < 0.01, f"sqrt(16) should equal 4.0, got {result_value}"
    
    print("✓ evaluate method tests passed")


async def test_execute():
    """Test the execute method."""
    print("\n=== Testing execute method ===")
    
    server = MCPServer()
    
    # Test batch operations
    result = await server._handle_execute({
        "operations": [
            {"id": "op1", "expression": "2 + 2"},
            {"id": "op2", "expression": "x * 3", "variables": {"x": 4}},
            {"id": "op3", "expression": "np.sqrt(16)"}
        ]
    })
    print(f"Batch operations: {result}")
    assert result["summary"]["total"] == 3, "Should have 3 operations"
    assert result["summary"]["successful"] == 3, "All operations should succeed"
    
    # Test with shared context
    result = await server._handle_execute({
        "context": {"base": 10},
        "operations": [
            {"id": "op1", "expression": "base + 5"},
            {"id": "op2", "expression": "base * 2"}
        ]
    })
    print(f"With shared context: {result}")
    assert result["summary"]["successful"] == 2, "Both operations should succeed"
    
    print("✓ execute method tests passed")


async def test_list_functions():
    """Test the list_functions method."""
    print("\n=== Testing list_functions method ===")
    
    server = MCPServer()
    
    # Test without filters
    result = await server._handle_list_functions({})
    print(f"All functions: {result['total_count']} functions")
    assert "categories" in result, "Should have categories"
    assert "builtins" in result["categories"], "Should have builtins category"
    assert "math" in result["categories"], "Should have math category"
    assert "numpy" in result["categories"], "Should have numpy category"
    
    # Test with category filter
    result = await server._handle_list_functions({"category": "math"})
    print(f"Math functions: {result['total_count']} functions")
    assert "math" in result["categories"], "Should have math category"
    assert "builtins" not in result["categories"], "Should not have builtins"
    
    # Test with search
    result = await server._handle_list_functions({"search": "sin"})
    print(f"Search 'sin': {result['total_count']} functions")
    assert result["total_count"] > 0, "Should find functions with 'sin'"
    
    print("✓ list_functions method tests passed")


async def test_get_config():
    """Test the get_config method."""
    print("\n=== Testing get_config method ===")
    
    server = MCPServer()
    
    result = await server._handle_get_config({})
    print(f"Config: {result}")
    assert "service" in result, "Should have service info"
    assert "server" in result, "Should have server info"
    assert "limits" in result, "Should have limits"
    assert "capabilities" in result, "Should have capabilities"
    
    print("✓ get_config method tests passed")


async def main():
    """Run all tests."""
    print("Starting Phase 3 MCP Integration Tests")
    print("=" * 50)
    
    try:
        await test_evaluate()
        await test_execute()
        await test_list_functions()
        await test_get_config()
        
        print("\n" + "=" * 50)
        print("✓ All tests passed!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
