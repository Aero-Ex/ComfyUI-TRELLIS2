import sys
import os
import torch
import logging
from pathlib import Path

# Add current dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trellis2.utils import gguf_utils
from trellis2.models import from_pretrained, _get_trellis2_models_dir

logging.basicConfig(level=logging.INFO)

# Get the actual models dir
TRELLIS_MODELS_DIR = Path(_get_trellis2_models_dir()).resolve()
print(f"Trellis Models Dir: {TRELLIS_MODELS_DIR}")

# Absolute paths (without extension)
MODEL_PATHS = [
    str(TRELLIS_MODELS_DIR / "ckpts" / "ss_flow_img_dit_1_3B_64_bf16"),
    str(TRELLIS_MODELS_DIR / "ckpts" / "slat_flow_img2shape_dit_1_3B_512_bf16"),
    str(TRELLIS_MODELS_DIR / "ckpts" / "slat_flow_img2shape_dit_1_3B_1024_bf16"),
    str(TRELLIS_MODELS_DIR / "ckpts" / "slat_flow_imgshape2tex_dit_1_3B_512_bf16"),
    str(TRELLIS_MODELS_DIR / "ckpts" / "slat_flow_imgshape2tex_dit_1_3B_1024_bf16"),
]

def verify_model(abs_path):
    print(f"\n{'='*70}")
    print(f"Verifying: {abs_path}")
    print(f"{'='*70}")
    
    try:
        print(f"  Loading model with enable_gguf=True, quant=Q8_0...")
        # Passing absolute path should trigger the first check in from_pretrained
        model = from_pretrained(abs_path, enable_gguf=True, gguf_quant="Q8_0")
        model.eval()
        
        # Check if layers are converted to GGML
        has_ggml = any("GGML" in layer.__class__.__name__ for name, layer in model.named_modules())
        print(f"  GGML Layers detected: {has_ggml}")
        
        # Dummy forward pass
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        # Infer input channels
        in_channels = 8
        if "img2shape" in abs_path:
            in_channels = 32
        elif "imgshape2tex" in abs_path:
            in_channels = 64
            
        print(f"  Performing dummy forward pass (in_channels={in_channels})...")
        x = torch.randn(1, 64, in_channels).to(device)
        t = torch.zeros(1).to(device)
        
        with torch.no_grad():
            try:
                # Try with minimal args
                out = model(x, t)
            except TypeError:
                # Try with cond
                cond = {"cond": torch.randn(1, 1, 1024).to(device)}
                out = model(x, t, **cond)
        
        print(f"  [PASS] Forward pass successful. Output shape: {out.shape}")
        return True
        
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
        return False

def main():
    results = []
    for p in MODEL_PATHS:
        results.append((p, verify_model(p)))
    
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)
    for p, success in results:
        status = "PASS" if success else "FAIL"
        print(f"{os.path.basename(p):<60} {status}")
    print("="*70)

if __name__ == "__main__":
    main()
