import os
import sys
from pathlib import Path

# Add current dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trellis2.models import _get_trellis2_models_dir

models_dir = _get_trellis2_models_dir()
print(f"Models Dir: {models_dir}")

rel_path = "ckpts/ss_flow_img_dit_1_3B_64_bf16"
gguf_quant = "Q8_0"

# Replicate from_pretrained logic
model_file_quant = os.path.join(models_dir, f"{rel_path}_{gguf_quant}.gguf")
config_file = os.path.join(models_dir, f"{rel_path}.json")

print(f"Checking for GGUF: {model_file_quant}")
print(f"Exists: {os.path.exists(model_file_quant)}")

print(f"Checking for JSON: {config_file}")
print(f"Exists: {os.path.exists(config_file)}")

# List contents of models_dir/ckpts
ckpts_dir = os.path.join(models_dir, "ckpts")
print(f"\nContents of {ckpts_dir}:")
if os.path.exists(ckpts_dir):
    for f in os.listdir(ckpts_dir):
        print(f" - {f}")
else:
    print(" - Directory does not exist!")
