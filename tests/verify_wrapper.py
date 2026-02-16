
import torch
import sys
import os
import unittest
from unittest.mock import MagicMock

# Add parent directory to path to import trellis2
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from trellis2.utils import gguf_utils

class TestDequantizeWrapper(unittest.TestCase):
    def test_dequantize_tensor_wrapper_with_native(self):
        """Verify that dequantize_tensor correctly calls the native function and handles device/subclass."""
        # 1. Setup mock native function
        mock_result = torch.randn(5, 5)
        # We simulate GGMLTensor by keeping it a subclass if we want, 
        # but let's just use a regular tensor for simplicity and check if device is handled.
        mock_native = MagicMock(return_value=mock_result)
        
        # Inject mock
        gguf_utils._native_dequantize_tensor = mock_native
        
        try:
            # 2. Call dequantize_tensor with extra args
            test_tensor = torch.zeros(1)
            target_device = "cpu"
            result = gguf_utils.dequantize_tensor(test_tensor, dtype=torch.float16, device=target_device)
            
            # 3. Verify native was called with only supported args
            mock_native.assert_called_once_with(test_tensor, dtype=torch.float16, dequant_dtype=None)
            
            # 4. Verify result is on correct device and is a regular tensor
            self.assertEqual(result.device.type, "cpu")
            self.assertEqual(result.dtype, torch.float16)
            self.assertIs(type(result), torch.Tensor)
            
        finally:
            # Cleanup
            gguf_utils._native_dequantize_tensor = None

    def test_dequantize_tensor_fallback(self):
        """Verify that dequantize_tensor still works normally when native is None."""
        gguf_utils._native_dequantize_tensor = None
        
        test_tensor = torch.randn(5, 5)
        result = gguf_utils.dequantize_tensor(test_tensor, dtype=torch.float32)
        
        self.assertTrue(torch.equal(result, test_tensor))
        self.assertIs(type(result), torch.Tensor)

if __name__ == "__main__":
    unittest.main()
