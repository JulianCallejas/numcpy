"""Tests for the MCP result formatter."""
import unittest
import numpy as np
from decimal import Decimal
from unittest.mock import patch, MagicMock, mock_open
# Import the module to test
from numcpymcp.evaluation.formatter import (
    MCPEncoder,
    format_result,
    format_error,
    to_json_serializable,
    fast_dumps
)

class TestMCPEncoder(unittest.TestCase):
    """Test cases for the MCPEncoder class."""

    def test_numpy_integer_types(self):
        """Test encoding of NumPy integer types."""
        encoder = MCPEncoder()
        self.assertEqual(encoder.encode(np.int32(42)), '42')
        self.assertEqual(encoder.encode(np.uint64(123)), '123')
        self.assertEqual(encoder.encode(np.int8(-5)), '-5')

    def test_numpy_floating_types(self):
        """Test encoding of NumPy floating-point types."""
        encoder = MCPEncoder()
        self.assertEqual(encoder.encode(np.float32(3.14)), '3.140000104904175')
        self.assertEqual(encoder.encode(np.float64(2.71828)), '2.71828')
        self.assertEqual(encoder.encode(np.float16(1.5)), '1.5')

    def test_special_floating_values(self):
        """Test encoding of special floating-point values."""
        encoder = MCPEncoder()
        # The encoder returns the string directly, not JSON-encoded
        self.assertEqual(encoder.encode(np.nan), 'NaN')
        self.assertEqual(encoder.encode(np.inf), 'Infinity')
        self.assertEqual(encoder.encode(-np.inf), '-Infinity')

    def test_numpy_boolean(self):
        """Test encoding of NumPy boolean types."""
        encoder = MCPEncoder()
        self.assertEqual(encoder.encode(np.bool_(True)), 'true')
        self.assertEqual(encoder.encode(np.bool_(False)), 'false')

    def test_numpy_array(self):
        """Test encoding of NumPy arrays."""
        encoder = MCPEncoder()
        arr = np.array([1, 2, 3])
        self.assertEqual(encoder.encode(arr), '[1, 2, 3]')
        
        # Test multi-dimensional array
        arr_2d = np.array([[1, 2], [3, 4]])
        self.assertEqual(encoder.encode(arr_2d), '[[1, 2], [3, 4]]')

    def test_decimal(self):
        """Test encoding of Decimal objects."""
        encoder = MCPEncoder()
        self.assertEqual(encoder.encode(Decimal('3.14')), '3.14')
        # JSON uses lowercase 'e' for scientific notation
        self.assertEqual(encoder.encode(Decimal('1e-10')), '1e-10')

    def test_sets(self):
        """Test encoding of set types."""
        encoder = MCPEncoder()
        self.assertEqual(encoder.encode({1, 2, 3}), '[1, 2, 3]')
        self.assertEqual(encoder.encode(frozenset([4, 5, 6])), '[4, 5, 6]')


def create_mock_get_array_info():
    """Create a mock get_array_info function for testing."""
    def mock_get_array_info(obj):
        if isinstance(obj, np.ndarray):
            return {
                'type': 'array',
                'size': obj.size,
                'shape': obj.shape,
                'dtype': str(obj.dtype),
                'is_numeric': np.issubdtype(obj.dtype, np.number),
                'is_float': np.issubdtype(obj.dtype, np.floating),
                'is_integer': np.issubdtype(obj.dtype, np.integer),
                'is_bool': np.issubdtype(obj.dtype, np.bool_)
            }
        elif isinstance(obj, (int, float, np.number)):
            return {
                'type': 'scalar',
                'size': 1,
                'is_numeric': True,
                'is_float': isinstance(obj, (float, np.floating)),
                'is_integer': isinstance(obj, (int, np.integer)) and not isinstance(obj, bool),
                'is_bool': isinstance(obj, (bool, np.bool_))
            }
        elif isinstance(obj, str):
            return {
                'type': 'scalar',
                'size': 1,
                'is_numeric': False,
                'is_float': False,
                'is_integer': False,
                'is_bool': False
            }
        elif obj is None:
            return {
                'type': 'null',
                'size': 0,
                'is_numeric': False,
                'is_float': False,
                'is_integer': False,
                'is_bool': False
            }
        else:
            return {
                'type': 'scalar',
                'size': 1,
                'is_numeric': False,
                'is_float': False,
                'is_integer': False,
                'is_bool': False
            }
    return mock_get_array_info

# class TestFormatResult(unittest.TestCase):
#     """Test cases for the format_result function."""

#     def setUp(self):
#         self.mock_get_array_info = create_mock_get_array_info()
#         self.validator_patcher = patch('numcpymcp.evaluation.validator.get_array_info', self.mock_get_array_info)
#         self.mock_validator = self.validator_patcher.start()
#         self.addCleanup(self.validator_patcher.stop)

#     def test_format_array(self):
#         """Test formatting of array results."""
#         # Setup the mock return value
#         self.mock_get_array_info.return_value = {
#             'type': 'array',
#             'size': 4,
#             'shape': (2, 2),
#             'dtype': 'int32',
#             'is_numeric': True,
#             'is_float': False,
#             'is_integer': True,
#             'is_bool': False
#         }
        
#         arr = np.array([[1, 2], [3, 4]])
#         result = format_result(arr)
        
#         self.assertEqual(result['type'], 'array')
#         # The data should be a 2D array since that's what we passed in
#         self.assertEqual(len(result['data']), 2)  # 2 rows
#         self.assertEqual(len(result['data'][0]), 2)  # 2 columns in first row
#         self.assertEqual(result['size'], 4)  # Total elements
#         self.assertFalse(result['preview'])
#         self.assertEqual(result['data'], [[1, 2], [3, 4]])  # Verify data structure
#         self.mock_get_array_info.assert_called_once_with(arr)

#     @patch('numcpymcp.evaluation.formatter.get_array_info', side_effect=create_mock_get_array_info())
#     def test_format_large_array_preview(self, mock_get_array_info):
#         """Test formatting of large arrays with preview."""
#         # The mock_get_array_info will handle the array info automatically
        
#         arr = np.arange(20)
#         result = format_result(arr)
        
#         self.assertEqual(result['type'], 'array')
#         self.assertEqual(len(result['data']), 10)  # Should be truncated to 10 elements
#         self.assertEqual(result['size'], 20)
#         self.assertTrue(result['preview'])

#     @patch('numcpymcp.evaluation.formatter.get_array_info', side_effect=create_mock_get_array_info())
#     def test_format_numeric(self, mock_get_array_info):
#         """Test formatting of numeric results."""
#         # Test integer
#         # The mock_get_array_info will handle the type info automatically
#         result = format_result(42)
#         self.assertEqual(result, {
#             'type': 'number',
#             'value': 42,
#             'is_float': False,
#             'is_integer': True
#         })
        
#         # Test float
#         mock_get_array_info.return_value['is_float'] = True
#         mock_get_array_info.return_value['is_integer'] = False
#         result = format_result(3.14)
#         self.assertEqual(result, {
#             'type': 'number',
#             'value': 3.14,
#             'is_float': True,
#             'is_integer': False
#         })

#     @patch('numcpymcp.evaluation.formatter.get_array_info', side_effect=create_mock_get_array_info())
#     def test_format_boolean(self, mock_get_array_info):
#         """Test formatting of boolean results."""
#         # The mock_get_array_info will handle the type info automatically
        
#         self.assertEqual(format_result(True), {'type': 'boolean', 'value': True})
#         self.assertEqual(format_result(False), {'type': 'boolean', 'value': False})

#     @patch('numcpymcp.evaluation.formatter.get_array_info', side_effect=create_mock_get_array_info())
#     def test_format_string(self, mock_get_array_info):
#         """Test formatting of string results."""
#         # The mock_get_array_info will handle the type info automatically
        
#         self.assertEqual(
#             format_result("hello"), 
#             {'type': 'string', 'value': 'hello'}
#         )

#     @patch('numcpymcp.evaluation.formatter.get_array_info', side_effect=create_mock_get_array_info())
#     def test_format_none(self, mock_get_array_info):
#         """Test formatting of None result."""
#         # The mock_get_array_info will handle None automatically
        
#         self.assertEqual(format_result(None), {'type': 'null', 'value': None})


# class TestFormatError(unittest.TestCase):
#     """Test cases for the format_error function."""

#     def test_format_standard_error(self):
#         """Test formatting of a standard exception."""
#         try:
#             raise ValueError("Invalid value")
#         except Exception as e:
#             error_info = format_error(e)
            
#         self.assertEqual(error_info['code'], -32000)
#         self.assertEqual(error_info['message'], 'Invalid value')
#         self.assertEqual(error_info['type'], 'ValueError')

#     def test_custom_error_code(self):
#         """Test error formatting with custom error code."""
#         class CustomError(Exception):
#             def __init__(self, message, code):
#                 super().__init__(message)
#                 self.code = code
        
#         try:
#             raise CustomError("Custom error", 1234)
#         except Exception as e:
#             error_info = format_error(e)
            
#         self.assertEqual(error_info['code'], 1234)
#         self.assertEqual(error_info['message'], 'Custom error')
#         self.assertEqual(error_info['type'], 'CustomError')

#     def test_error_with_data(self):
#         """Test error formatting with additional data."""
#         class DataError(Exception):
#             def __init__(self, message, data):
#                 super().__init__(message)
#                 self.data = data
        
#         try:
#             raise DataError("Error with data", {"key": "value", "count": 42})
#         except Exception as e:
#             error_info = format_error(e)
            
#         self.assertEqual(error_info['data'], {"key": "value", "count": 42})


# class TestToJsonSerializable(unittest.TestCase):
#     """Test cases for the to_json_serializable function."""

#     def test_primitive_types(self):
#         """Test conversion of primitive types."""
#         self.assertEqual(to_json_serializable(42), 42)
#         self.assertEqual(to_json_serializable(3.14), 3.14)
#         self.assertEqual(to_json_serializable("test"), "test")
#         self.assertEqual(to_json_serializable(True), True)
#         self.assertIsNone(to_json_serializable(None))

#     def test_collections(self):
#         """Test conversion of collections."""
#         self.assertEqual(to_json_serializable([1, 2, 3]), [1, 2, 3])
#         self.assertEqual(
#             to_json_serializable({"a": 1, "b": 2}), 
#             {"a": 1, "b": 2}
#         )
#         self.assertEqual(
#             to_json_serializable((1, 2, 3)), 
#             [1, 2, 3]
#         )

#     def test_numpy_types(self):
#         """Test conversion of NumPy types."""
#         self.assertEqual(to_json_serializable(np.int32(42)), 42)
#         self.assertEqual(to_json_serializable(np.float64(3.14)), 3.14)
#         # For array, we need to convert to list first
#         arr = np.array([1, 2, 3])
#         result = to_json_serializable(arr)
#         self.assertIsInstance(result, list)
#         self.assertEqual(result, [1, 2, 3])
#         self.assertEqual(to_json_serializable(np.bool_(True)), True)

#     def test_decimal(self):
#         """Test conversion of Decimal."""
#         self.assertEqual(to_json_serializable(Decimal('3.14')), 3.14)
#         self.assertEqual(to_json_serializable(Decimal('1e-10')), 1e-10)


# class TestFastDumps(unittest.TestCase):
#     """Test cases for the fast_dumps function."""

#     @patch('numcpymcp.evaluation.formatter.HAS_ORJSON', True)
#     @patch('numcpymcp.evaluation.formatter.orjson')
#     def test_fast_dumps_with_orjson(self, mock_orjson):
#         """Test fast_dumps when orjson is available."""
#         test_data = {"a": 1, "b": 2}
#         fast_dumps(test_data)
#         mock_orjson.dumps.assert_called_once_with(
#             test_data,
#             option=mock_orjson.OPT_SERIALIZE_NUMPY | mock_orjson.OPT_NON_STR_KEYS
#         )

#     @patch('numcpymcp.evaluation.formatter.HAS_ORJSON', False)
#     @patch('numcpymcp.evaluation.formatter.json')
#     def test_fast_dumps_without_orjson(self, mock_json):
#         """Test fast_dumps when orjson is not available."""
#         test_data = {"a": 1, "b": 2}
#         mock_json.dumps.return_value = '{"a": 1, "b": 2}'
        
#         result = fast_dumps(test_data)
        
#         mock_json.dumps.assert_called_once_with(
#             test_data,
#             cls=MCPEncoder
#         )
#         mock_json.dumps.return_value.encode.assert_called_once_with('utf-8')
#         self.assertEqual(result, b'{"a": 1, "b": 2}')


if __name__ == '__main__':
    unittest.main()

