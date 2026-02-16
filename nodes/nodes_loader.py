"""Model loading nodes for TRELLIS.2.

This returns a lightweight config object - actual model loading
happens inside @isolated subprocess methods.
"""

try:
    from .trellis2_config import Trellis2ModelConfig
except ImportError:
    from trellis2_config import Trellis2ModelConfig

# Resolution modes (matching original TRELLIS.2)
RESOLUTION_MODES = ['512', '1024_cascade', '1536_cascade']

# Attention backend options
ATTN_BACKENDS = ['flash_attn', 'xformers', 'sdpa', 'sageattn']

# VRAM usage modes
VRAM_MODES = ['keep_loaded', 'cpu_offload', 'disk_offload']

# Model Formats
MODEL_FORMATS = [
    'original (fp16)',
    'fp8_scaled',
    'GGUF_Q8_0',
    'GGUF_Q6_K',
    'GGUF_Q5_K_M',
    'GGUF_Q5_K_S',
    'GGUF_Q4_K_M',
    'GGUF_Q4_K_S',
]


class LoadTrellis2Models:
    """Load TRELLIS.2 models for 3D generation."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "resolution": (RESOLUTION_MODES, {"default": '1024_cascade', "tooltip": "512: Fast preview. 1024: High-quality (Recommended). 1536: Extreme detail."}),
                "model_format": (MODEL_FORMATS, {"default": "original (fp16)", "tooltip": "original: Standard weights. fp8: Half VRAM. GGUF: Compressed for low-VRAM cards."}),
            },
            "optional": {
                "attn_backend": (ATTN_BACKENDS, {"default": "flash_attn", "tooltip": "flash_attn: Fastest (Ada/Hopper). xformers: Efficient fallback. sdpa: Native fallback."}),
                "vram_mode": (VRAM_MODES, {"default": "keep_loaded", "tooltip": "keep_loaded: Fastest (~12GB+). cpu_offload: Balanced (~8GB). disk_offload: Safest for low VRAM or 1536 resolution."}),
                "direct_mode": ("BOOLEAN", {"default": False, "tooltip": "Bypass isolated environment. Use only if venvs are blocked by your host."}),
            }
        }

    RETURN_TYPES = ("TRELLIS2_MODEL_CONFIG",)
    RETURN_NAMES = ("model_config",)
    FUNCTION = "load_models"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Load TRELLIS.2 model configuration for high-quality image-to-3D generation.

This node initializes the model configuration and settings used by all subsequent generation nodes.

Parameters:
- resolution: 
    * 512: Fast preview quality (lowest VRAM).
    * 1024_cascade: High quality (recommended). Uses a 512->1024 refinement pass.
    * 1536_cascade: Extreme resolution. Requires significant VRAM for decoding.
- model_format:
    * original (fp16): Standard weights. High quality, ~8GB per model.
    * fp8_scaled: 8-bit quantized weights. Half the VRAM for flow models, near-identical quality.
    * GGUF_*: Various quantization levels (Q8_0 to Q4_K_S). Significant VRAM savings with minimal quality loss.
- attn_backend:
    * flash_attn: Fastest (requires Ninja & CUDA architecture 8.0+).
    * xformers: Efficient fallback (highly recommended for non-Ada/Hopper cards).
    * sdpa: PyTorch native attention. Compatibility fallback.
- vram_mode:
    * keep_loaded: All components stay in VRAM. Fastest, but requires ~12GB+ total.
    * cpu_offload: Unused models move to RAM. Best for 12GB cards.
    * disk_offload: Unused models are deleted and reloaded. Safest for 8GB cards or high resolutions.
- direct_mode:
    * If enabled, bypasses the isolated environment. Useful only for specific cloud providers (e.g. SageMaker) that block venvs.
"""

    def load_models(self, resolution='1024_cascade', attn_backend="flash_attn", vram_mode="keep_loaded", model_format="original (fp16)", direct_mode=False):
        print(f"[TRELLIS2-DEBUG] LoadTrellis2Models.load_models: resolution={resolution}, attn_backend={attn_backend}, vram_mode={vram_mode}, model_format={model_format}, direct_mode={direct_mode}")
        
        # Parse format
        enable_gguf = "GGUF" in model_format
        gguf_quant = model_format.replace("GGUF_", "") if enable_gguf else "Q8_0"
        enable_fp8 = model_format == "fp8_scaled"
        # Create lightweight config object
        # Actual model loading happens in @isolated subprocess methods (unless direct_mode is True)
        config = Trellis2ModelConfig(
            model_name="microsoft/TRELLIS.2-4B",
            resolution=resolution,
            attn_backend=attn_backend,
            vram_mode=vram_mode,
            enable_gguf=enable_gguf,
            gguf_quant=gguf_quant,
            enable_fp8=enable_fp8,
            direct_mode=direct_mode,
        )
        return (config,)


NODE_CLASS_MAPPINGS = {
    "LoadTrellis2Models": LoadTrellis2Models,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadTrellis2Models": "Load TRELLIS.2 Models",
}
