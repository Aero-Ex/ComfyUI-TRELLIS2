from typing import *
import gc
import sys
import torch
import torch.nn as nn
from .. import models
from ..utils.disk_offload import DiskOffloadManager


def _get_trellis2_models_dir():
    """Get the ComfyUI/models/trellis2 directory."""
    import os
    try:
        import folder_paths
        models_dir = os.path.join(folder_paths.models_dir, "trellis2")
    except ImportError:
        models_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "models", "trellis2")
    os.makedirs(models_dir, exist_ok=True)
    return models_dir


class Pipeline:
    """
    A base class for pipelines.
    """
    def __init__(
        self,
        models: dict[str, nn.Module] = None,
        disk_offload_manager: DiskOffloadManager = None,
    ):
        if models is None:
            return
        self.models = models
        self.disk_offload_manager = disk_offload_manager
        self.keep_model_loaded = True  # Default: keep models on GPU
        for model in self.models.values():
            if model is not None:  # Skip None placeholders (progressive loading)
                model.eval()

    @staticmethod
    def from_pretrained(
        path: str,
        models_to_load: list = None,
        enable_disk_offload: bool = False,
        enable_gguf: bool = False,
        gguf_quant: str = "Q8_0",
        enable_fp8: bool = False,
    ) -> "Pipeline":
        """
        Load a pretrained model.

        Args:
            path: Path to the model (local or HuggingFace repo)
            models_to_load: Optional list of model keys to load. If None, loads all models.
            enable_disk_offload: If True, models are NOT loaded upfront - they're loaded
                                 on-demand when first needed, then unloaded after use.
                                 This enables running on GPUs with limited VRAM.
            enable_gguf: Enable GGUF quantized model loading.
            gguf_quant: GGUF quantization type (e.g., Q8_0, Q4_K).
            enable_fp8: Enable FP8 scaled safetensors loading.
        """
        print(f"[TRELLIS2-DEBUG] Initializing Pipeline.from_pretrained(path={path}, enable_gguf={enable_gguf}, quant={gguf_quant}, enable_fp8={enable_fp8})", file=sys.stderr, flush=True)

        import os
        import json
        import shutil

        is_local = os.path.exists(f"{path}/pipeline.json")

        # Check for cached pipeline.json in ComfyUI/models/trellis2
        models_dir = _get_trellis2_models_dir()
        cached_config = os.path.join(models_dir, "pipeline.json")

        if is_local:
            print(f"[TRELLIS2] Loading pipeline config from local path...", file=sys.stderr, flush=True)
            config_file = f"{path}/pipeline.json"
        elif os.path.exists(cached_config):
            print(f"[TRELLIS2] Loading pipeline config from local cache...", file=sys.stderr, flush=True)
            config_file = cached_config
        else:
            if path == "microsoft/TRELLIS.2-4B":
                print(f"[TRELLIS2-DEBUG] Redirecting pipeline source to community repo: Aero-Ex/Trellis2-GGUF", file=sys.stderr)
                path = "Aero-Ex/Trellis2-GGUF"
            from huggingface_hub import hf_hub_download
            print(f"[TRELLIS2] Downloading pipeline config from HuggingFace ({path})...", file=sys.stderr, flush=True)
            hf_config = hf_hub_download(path, "pipeline.json")
            # Cache it
            shutil.copy2(hf_config, cached_config)
            config_file = cached_config

        with open(config_file, 'r') as f:
            args = json.load(f)['args']

        # Create disk offload manager if enabled
        disk_offload_manager = DiskOffloadManager() if enable_disk_offload else None

        _models = {}
        # Filter to only load requested models
        model_items = [(k, v) for k, v in args['models'].items()
                       if models_to_load is None or k in models_to_load]
        total_models = len(model_items)

        if models_to_load:
            skipped = len(args['models']) - total_models
            if enable_disk_offload:
                print(f"[TRELLIS2] Registering {total_models} models for progressive loading (skipping {skipped} not needed)", file=sys.stderr, flush=True)
            else:
                print(f"[TRELLIS2] Loading {total_models} models (skipping {skipped} not needed for this resolution)", file=sys.stderr, flush=True)

        for i, (k, v) in enumerate(model_items, 1):
            # Check if v is already a full HuggingFace path (org/repo/file pattern)
            # Full paths have 3+ parts; relative paths like "ckpts/model" have only 2
            v_parts = v.split('/')
            if len(v_parts) >= 3 and not v.startswith('ckpts/'):
                # Already a full path (e.g., "microsoft/TRELLIS-image-large/ckpts/...")
                model_path = v
            else:
                # Relative path, prepend the base repo
                model_path = f"{path}/{v}"

            print(f"[TRELLIS2-DEBUG]   Processing model item {i}/{total_models}: {k} -> {model_path}", file=sys.stderr, flush=True)

            if enable_disk_offload:
                # PROGRESSIVE LOADING: Don't load model now, just ensure files are cached
                # and register path for on-demand loading later
                print(f"[TRELLIS2-DEBUG]   Registering {k} for on-demand loading...", file=sys.stderr, flush=True)
                weights_path = Pipeline._ensure_model_cached(model_path, models_dir, enable_gguf, gguf_quant, enable_fp8)
                disk_offload_manager.register(k, weights_path)
                _models[k] = None  # Placeholder - will be loaded on-demand
                print(f"[TRELLIS2-DEBUG]   Registered {k} (path: {os.path.basename(weights_path)})", file=sys.stderr, flush=True)
            else:
                # IMMEDIATE LOADING: Load model to GPU now (original behavior)
                print(f"[TRELLIS2-DEBUG]   Loading {k} to GPU...", file=sys.stderr, flush=True)
                _models[k] = models.from_pretrained(
                    model_path,
                    disk_offload_manager=disk_offload_manager,
                    model_key=k,
                    enable_gguf=enable_gguf,
                    gguf_quant=gguf_quant,
                    enable_fp8=enable_fp8,
                )
                print(f"[TRELLIS2-DEBUG]   Loaded {k} to GPU", file=sys.stderr, flush=True)

        new_pipeline = Pipeline(_models, disk_offload_manager=disk_offload_manager)
        new_pipeline._repo_id = path
        new_pipeline._pretrained_args = args
        new_pipeline.enable_gguf = enable_gguf
        new_pipeline.gguf_quant = gguf_quant
        new_pipeline.enable_fp8 = enable_fp8
        if enable_disk_offload:
            print(f"[TRELLIS2] All {total_models} models registered for progressive loading!", file=sys.stderr, flush=True)
        else:
            print(f"[TRELLIS2] All {total_models} models loaded!", file=sys.stderr, flush=True)
        return new_pipeline

    @staticmethod
    def _ensure_model_cached(model_path: str, models_dir: str, enable_gguf: bool = False, gguf_quant: str = "Q8_0", enable_fp8: bool = False) -> str:
        """
        Ensure model config and weights are cached locally.
        Returns the path to the safetensors or gguf file.

        This downloads files if needed but does NOT load them into GPU memory.
        """
        import os
        import shutil

        # Parse the path to determine if local or HuggingFace
        path_parts = model_path.split('/')

        # Selection logic: Strictly follow flags, no auto-detection fallbacks
        if enable_gguf:
            if os.path.exists(f"{model_path}_{gguf_quant}.gguf") and os.path.exists(f"{model_path}.json"):
                return f"{model_path}_{gguf_quant}.gguf"
            if os.path.exists(f"{model_path}.gguf") and os.path.exists(f"{model_path}.json"):
                return f"{model_path}.gguf"
        elif enable_fp8:
            if os.path.exists(f"{model_path}_fp8.safetensors") and os.path.exists(f"{model_path}.json"):
                return f"{model_path}_fp8.safetensors"
        else:
            if os.path.exists(f"{model_path}.safetensors") and os.path.exists(f"{model_path}.json"):
                return f"{model_path}.safetensors"

        # HuggingFace path
        repo_id = f'{path_parts[0]}/{path_parts[1]}'
        model_name = '/'.join(path_parts[2:])
        
        # Override repo_id for community repo if any Microsoft repo was requested
        if repo_id and repo_id.startswith("microsoft/"):
            print(f"[TRELLIS2-DEBUG] Redirecting {repo_id} to community repo: Aero-Ex/Trellis2-GGUF", file=sys.stderr)
            repo_id = "Aero-Ex/Trellis2-GGUF"

        # Normalize path separators for this OS (Windows uses backslash)
        model_name_normalized = model_name.replace('/', os.sep)
        
        # Local paths are ALWAYS flat (ckpts/...) to match user request
        local_config = os.path.join(models_dir, f"{model_name_normalized}.json")
        local_weights = os.path.join(models_dir, f"{model_name_normalized}.safetensors")
        local_gguf_quant = os.path.join(models_dir, f"{model_name_normalized}_{gguf_quant}.gguf")
        local_gguf = os.path.join(models_dir, f"{model_name_normalized}.gguf")
        local_fp8 = os.path.join(models_dir, f"{model_name_normalized}_fp8.safetensors")

        # Create subdirectories if needed
        os.makedirs(os.path.dirname(local_config), exist_ok=True)

        # Cache search logic: Strictly follow flags
        if os.path.exists(local_config):
            if enable_gguf:
                if os.path.exists(local_gguf_quant): return local_gguf_quant
                if os.path.exists(local_gguf): return local_gguf
            elif enable_fp8:
                if os.path.exists(local_fp8): return local_fp8
            
            # Global fallback: if Safetensors exist, returning them avoids extremely slow redundant HF API checks
            if os.path.exists(local_weights):
                return local_weights

        # Download from HuggingFace
        from huggingface_hub import hf_hub_download
        
        # Ensure config is present - preferred from the community repo if available, else Microsoft
        if not os.path.exists(local_config):
            hf_config_repo = repo_id
            hf_config_path = models._get_mapped_repo_path(model_name).replace(os.sep, '/') + ".json"
            print(f"[TRELLIS2]   Downloading config: {hf_config_path} from {hf_config_repo}", file=sys.stderr, flush=True)
            try:
                hf_hub_download(
                    repo_id=hf_config_repo,
                    filename=hf_config_path,
                    local_dir=models_dir,
                    local_dir_use_symlinks=False
                )
                # Apply flat mapping immediately for the config
                src = os.path.join(models_dir, hf_config_path.replace('/', os.sep))
                if os.path.exists(src):
                    if src != local_config:
                        if os.path.exists(local_config): os.remove(local_config)
                        os.rename(src, local_config)
            except Exception as e:
                # Fallback to microsoft/TRELLIS.2-4B for configs if possible
                fallback_repo = "microsoft/TRELLIS.2-4B"
                print(f"[TRELLIS2]   Config not in community repo, falling back to {fallback_repo}: {e}", file=sys.stderr)
                hf_hub_download(
                    repo_id=fallback_repo,
                    filename=f"{model_name}.json",
                    local_dir=models_dir,
                    local_dir_use_symlinks=False
                )

        print(f"[TRELLIS2]   Downloading {model_name} weights from {repo_id} (this may take a while)...", file=sys.stderr, flush=True)

        # Download from HuggingFace: Strictly follow requested format with fallback
        mapped_name = models._get_mapped_repo_path(model_name)
        if enable_gguf:
            try:
                filename_quant = f"{mapped_name}_{gguf_quant}.gguf"
                hf_hub_download(repo_id, filename_quant, local_dir=models_dir, local_dir_use_symlinks=False)
                # Apply flat mapping immediately to return correct path
                src = os.path.join(models_dir, filename_quant.replace('/', os.sep))
                if os.path.exists(src):
                    if src != local_gguf_quant:
                        if os.path.exists(local_gguf_quant): os.remove(local_gguf_quant)
                        os.rename(src, local_gguf_quant)
                return local_gguf_quant
            except Exception:
                try:
                    filename_plain = f"{mapped_name}.gguf"
                    print(f"[TRELLIS2]   Requested quant not found, trying generic GGUF: {filename_plain}...", file=sys.stderr, flush=True)
                    hf_hub_download(repo_id, filename_plain, local_dir=models_dir, local_dir_use_symlinks=False)
                    src = os.path.join(models_dir, filename_plain.replace('/', os.sep))
                    if os.path.exists(src):
                        if src != local_gguf:
                            if os.path.exists(local_gguf): os.remove(local_gguf)
                            os.rename(src, local_gguf)
                    return local_gguf
                except Exception:
                    print(f"[TRELLIS2]   GGUF not found on repository ({repo_id}), falling back to Safetensors", file=sys.stderr)
                    # Use standard safetensors fallback
                    weights_filename = f"{mapped_name}.safetensors"
                    hf_hub_download(repo_id, weights_filename, local_dir=models_dir, local_dir_use_symlinks=False)
                    src = os.path.join(models_dir, weights_filename.replace('/', os.sep))
                    if os.path.exists(src):
                        if src != local_weights:
                            if os.path.exists(local_weights): os.remove(local_weights)
                            os.rename(src, local_weights)
                    return local_weights
        elif enable_fp8:
            try:
                hf_weights_path = f"{mapped_name}_fp8.safetensors"
                hf_hub_download(repo_id, hf_weights_path, local_dir=models_dir, local_dir_use_symlinks=False)
                src = os.path.join(models_dir, hf_weights_path.replace('/', os.sep))
                if os.path.exists(src):
                    if src != local_fp8:
                        if os.path.exists(local_fp8): os.remove(local_fp8)
                        os.rename(src, local_fp8)
                return local_fp8
            except Exception:
                print(f"[TRELLIS2]   FP8 not found on repository ({repo_id}), falling back to Safetensors", file=sys.stderr)
                # Use standard safetensors fallback
                weights_filename = f"{mapped_name}.safetensors"
                hf_hub_download(repo_id, weights_filename, local_dir=models_dir, local_dir_use_symlinks=False)
                src = os.path.join(models_dir, weights_filename.replace('/', os.sep))
                if os.path.exists(src):
                    if src != local_weights:
                        if os.path.exists(local_weights): os.remove(local_weights)
                        os.rename(src, local_weights)
                return local_weights
        else:
            hf_weights_path = f"{mapped_name}.safetensors"
            hf_hub_download(repo_id, hf_weights_path, local_dir=models_dir, local_dir_use_symlinks=False)
            src = os.path.join(models_dir, hf_weights_path.replace('/', os.sep))
            if os.path.exists(src):
                if src != local_weights:
                    if os.path.exists(local_weights): os.remove(local_weights)
                    os.rename(src, local_weights)
            return local_weights

    @property
    def device(self) -> torch.device:
        if hasattr(self, '_device'):
            return self._device
        for model in self.models.values():
            if hasattr(model, 'device'):
                return model.device
        for model in self.models.values():
            if hasattr(model, 'parameters'):
                try:
                    return next(model.parameters()).device
                except StopIteration:
                    continue  # Model might be unloaded
        raise RuntimeError("No device found.")

    def to(self, device: torch.device) -> None:
        for model in self.models.values():
            if model is not None:
                model.to(device)

    def cuda(self) -> None:
        self.to(torch.device("cuda"))

    def cpu(self) -> None:
        self.to(torch.device("cpu"))

    @property
    def low_vram(self) -> bool:
        return getattr(self, '_low_vram', False)

    @low_vram.setter
    def low_vram(self, value: bool) -> None:
        self._low_vram = value
        # Propagate to all loaded models
        for model in self.models.values():
            if model is not None and hasattr(model, 'low_vram'):
                model.low_vram = value

    def _load_model(self, model_key: str, device: torch.device = None) -> nn.Module:
        """
        Load a model to GPU - either move existing or load from disk.

        With progressive loading (disk_offload mode), models are loaded on-demand
        the first time they're needed, then unloaded after use to free VRAM.
        """
        if device is None:
            device = self.device

        model = self.models.get(model_key)

        # If model is None, load it from disk (first-time or after unload)
        if model is None and self.disk_offload_manager is not None:
            weights_path = self.disk_offload_manager.get_path(model_key)
            if weights_path:
                print(f"[TRELLIS2-DEBUG] _load_model({model_key}): Loading from disk cache", file=sys.stderr, flush=True)
                # Config is same path but with .json (remove weight suffixes)
                config_path = weights_path
                # Order matters: strip long suffixes first, and only from the end
                suffixes = ['_Q8_0.gguf', '_Q6_K.gguf', '_Q5_K_M.gguf', '_Q5_K_S.gguf', '_Q4_K_M.gguf', '_Q4_K_S.gguf', '.gguf', '_fp8.safetensors', '.safetensors']
                for sfx in suffixes:
                    if config_path.endswith(sfx):
                        config_path = config_path[:-len(sfx)]
                        break
                
                print(f"[TRELLIS2-DEBUG]   Config path: {config_path}", file=sys.stderr, flush=True)
                print(f"[TRELLIS2-DEBUG]   Weights path: {weights_path}", file=sys.stderr, flush=True)

                mem_before = torch.cuda.memory_allocated() / 1024**2
                print(f"[TRELLIS2] Loading {model_key} to {device}... (VRAM before: {mem_before:.0f} MB)", file=sys.stderr, flush=True)
                # Determine dtype and use_fp16 based on low_vram
                load_kwargs = {}
                if self.low_vram:
                    load_kwargs['use_fp16'] = True
                    load_kwargs['dtype'] = 'float16'

                model = models.from_pretrained(
                    config_path, 
                    device=str(device),
                    enable_gguf=getattr(self, 'enable_gguf', False),
                    gguf_quant=getattr(self, 'gguf_quant', 'Q8_0'),
                    enable_fp8=getattr(self, 'enable_fp8', False),
                    repo_id=getattr(self, '_repo_id', None),
                    **load_kwargs
                )
                model.eval()
                # Apply low_vram setting if enabled
                if self.low_vram and hasattr(model, 'low_vram'):
                    print(f"[TRELLIS2-DEBUG]   Enabling low_vram for {model_key}", file=sys.stderr, flush=True)
                    model.low_vram = True
                self.models[model_key] = model
                # Enable activation checkpointing for memory reduction (cpu_offload or disk_offload mode)
                if not self.keep_model_loaded and hasattr(model, 'blocks'):
                    for block in model.blocks:
                        if hasattr(block, 'use_checkpoint'):
                            block.use_checkpoint = True
                    print(f"[TRELLIS2] {model_key} checkpointing enabled", file=sys.stderr, flush=True)
                mem_after = torch.cuda.memory_allocated() / 1024**2
                print(f"[TRELLIS2] {model_key} loaded (VRAM after: {mem_after:.0f} MB)", file=sys.stderr, flush=True)
        elif model is not None:
            # Model exists, just move to device if needed
            print(f"[TRELLIS2-DEBUG] _load_model({model_key}): Model already loaded, ensuring device {device}", file=sys.stderr, flush=True)
            model.to(device)
        else:
            print(f"[TRELLIS2-DEBUG] _load_model({model_key}): Error - model not found and no offload manager", file=sys.stderr, flush=True)

        return model

    def _unload_model(self, model_key: str) -> None:
        """
        Unload a model to free VRAM.

        With progressive loading, the model is deleted entirely and will be
        reloaded from disk the next time it's needed.
        """
        if self.keep_model_loaded:
            print(f"[TRELLIS2-DEBUG] _unload_model({model_key}): keep_model_loaded=True, skipping", file=sys.stderr, flush=True)
            return  # Keep model loaded, do nothing

        model = self.models.get(model_key)
        if model is not None:
            mem_before = torch.cuda.memory_allocated() / 1024**2
            reserved_before = torch.cuda.memory_reserved() / 1024**2
            print(f"[TRELLIS2] Unloading {model_key}... (allocated: {mem_before:.0f} MB, reserved: {reserved_before:.0f} MB)", file=sys.stderr, flush=True)
            # Delete the model entirely
            self.models[model_key] = None
            del model
            gc.collect()
            torch.cuda.empty_cache()
            mem_after = torch.cuda.memory_allocated() / 1024**2
            reserved_after = torch.cuda.memory_reserved() / 1024**2
            print(f"[TRELLIS2] {model_key} unloaded (allocated: {mem_after:.0f} MB, reserved: {reserved_after:.0f} MB)", file=sys.stderr, flush=True)
            print(f"[TRELLIS2-DEBUG] _unload_model({model_key}): VRAM reduction: {mem_before - mem_after:.0f} MB", file=sys.stderr, flush=True)
        else:
            print(f"[TRELLIS2-DEBUG] _unload_model({model_key}): Model already unloaded", file=sys.stderr, flush=True)
