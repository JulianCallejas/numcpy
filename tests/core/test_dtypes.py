"""Tests for data type handling and conversions."""
import unittest
import numpy as np

class TestDtypes(unittest.TestCase):
    """Test cases for data type handling and conversions."""

    def test_numeric_type_conversion(self):
        """Test conversion between numeric types."""
        # Integer to float conversion
        arr_int = np.array([1, 2, 3], dtype=np.int32)
        arr_float = arr_int.astype(np.float32)
        self.assertEqual(arr_float.dtype, np.float32)
        np.testing.assert_array_equal(arr_float, [1.0, 2.0, 3.0])

        # Float to integer conversion (truncation)
        arr_float = np.array([1.7, 2.3, 3.9], dtype=np.float32)
        arr_int = arr_float.astype(np.int32)
        self.assertEqual(arr_int.dtype, np.int32)
        np.testing.assert_array_equal(arr_int, [1, 2, 3])

    def test_boolean_conversion(self):
        """Test boolean type conversion."""
        # Numeric to boolean
        arr_num = np.array([0, 1, -1, 0.5, 0.0])
        arr_bool = arr_num.astype(bool)
        expected = np.array([False, True, True, True, False])
        np.testing.assert_array_equal(arr_bool, expected)

        # String to boolean
        arr_str = np.array(['True', 'False', 'True', 'False'])
        arr_bool = arr_str.astype(bool)
        np.testing.assert_array_equal(arr_bool, [True, True, True, True])

    def test_string_conversion(self):
        """Test string type conversion."""
        # Numeric to string
        arr_num = np.array([1, 2, 3])
        arr_str = arr_num.astype(str)
        np.testing.assert_array_equal(arr_str, ['1', '2', '3'])

        # Boolean to string
        arr_bool = np.array([True, False, True])
        arr_str = arr_bool.astype(str)
        np.testing.assert_array_equal(arr_str, ['True', 'False', 'True'])

    def test_datetime_conversion(self):
        """Test datetime type conversion."""
        # String to datetime
        dates = ['2023-01-01', '2023-01-02']
        arr_dt = np.array(dates, dtype='datetime64')
        self.assertEqual(arr_dt.dtype, np.dtype('datetime64[D]'))
        
        # Timestamp to datetime
        timestamps = [1672531200, 1672617600]  # 2023-01-01 and 2023-01-02
        arr_dt = np.array(timestamps, dtype='datetime64[s]')
        self.assertEqual(arr_dt.dtype, np.dtype('datetime64[s]'))

    def test_type_promotion(self):
        """Test type promotion rules."""
        # Integer + Float -> Float (NumPy promotes to float64 by default)
        arr_int = np.array([1, 2, 3], dtype=np.int32)
        arr_float = np.array([1.5, 2.5, 3.5], dtype=np.float32)
        result = arr_int + arr_float
        # NumPy typically promotes to float64 for mixed operations
        self.assertEqual(result.dtype, np.float64)
        # Verify the operation results are correct
        expected = np.array([2.5, 4.5, 6.5], dtype=np.float64)
        np.testing.assert_array_almost_equal(result, expected)

        # Integer + Boolean -> Integer
        arr_bool = np.array([True, False, True])
        result = arr_int + arr_bool
        self.assertEqual(result.dtype, np.int32)
        np.testing.assert_array_equal(result, [2, 2, 4])

    def test_structured_arrays(self):
        """Test structured array type handling."""
        # Create structured array
        dtype = [('name', 'U10'), ('age', 'i4'), ('weight', 'f4')]
        data = [('Alice', 25, 55.5), ('Bob', 45, 85.2)]
        arr = np.array(data, dtype=dtype)
        
        # Test field access
        self.assertEqual(arr['name'].dtype, np.dtype('U10'))
        self.assertEqual(arr['age'].dtype, np.dtype('i4'))
        self.assertEqual(arr['weight'].dtype, np.dtype('f4'))
        
        # Test field conversion - Note: In NumPy, the dtype of a field in a structured array
        # doesn't change with assignment, but the values are cast to the field's dtype
        original_dtype = arr['age'].dtype
        arr['age'] = arr['age'].astype('f4')
        self.assertEqual(arr['age'].dtype, original_dtype)  # dtype should remain the same
        # Verify values were properly cast
        np.testing.assert_array_equal(arr['age'], np.array([25, 45], dtype='i4'))

    def test_object_arrays(self):
        """Test object array type handling."""
        # Create object array with mixed types
        arr = np.array([1, 'two', 3.0, [1, 2, 3]], dtype=object)
        self.assertEqual(arr.dtype, np.dtype('O'))
        
        # Test type preservation
        self.assertIsInstance(arr[0], int)
        self.assertIsInstance(arr[1], str)
        self.assertIsInstance(arr[2], float)
        self.assertIsInstance(arr[3], list)

if __name__ == '__main__':
    unittest.main()
