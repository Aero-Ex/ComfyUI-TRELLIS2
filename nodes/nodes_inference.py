"""Inference nodes for TRELLIS.2 Image-to-3D generation.

All GPU inference runs inside isolated subprocess via @smart_isolated decorator.
"""

try:
    from .utils.isolation import smart_isolated
except ImportError:
    from utils.isolation import smart_isolated


@smart_isolated(env="trellis2", import_paths=[".", ".."])
class Trellis2GetConditioning:
    """Extract image conditioning using DinoV3 for TRELLIS.2."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_config": ("TRELLIS2_MODEL_CONFIG", {"tooltip": "Model settings from Load TRELLIS.2 Models."}),
                "image": ("IMAGE", {"tooltip": "Input object image (should be well-lit/centered)."}),
                "mask": ("MASK", {"tooltip": "Object mask (White=Object, Black=Background)."}),
                "include_1024": ("BOOLEAN", {"default": True, "tooltip": "Extract features for high-res modes. Turn off only for 512 mode."}),
                "background_color": (["black", "gray", "white"], {"default": "black", "tooltip": "Fills area behind mask. Black is standard."}),
            },
        }

    RETURN_TYPES = ("TRELLIS2_CONDITIONING", "IMAGE")
    RETURN_NAMES = ("conditioning", "preprocessed_image")
    FUNCTION = "get_conditioning"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Extract semantic and geometric features from a single image and mask.

This conditioning is the core 'instruction' for the 3D model.

Parameters:
- model_config: Connection to "Load TRELLIS.2 Models" node.
- image: The input image. Must be well-lit and centered.
- mask: A black & white mask defining the object (White=Object, Black=Background).
- include_1024: Pre-computes features for the 1024/1536 resolution modes. Turn off to save a small amount of memory if only using 512 mode.
- background_color: The color used to fill the background behind the mask. Black is standard; matching the average object color can sometimes help with thin parts.
"""

    def get_conditioning(self, model_config, image, mask, include_1024=True, background_color="black"):
        # All heavy imports happen inside subprocess
        try:
            from .utils.stages import run_conditioning
        except ImportError:
            from utils.stages import run_conditioning

        conditioning, preprocessed_image = run_conditioning(
            model_config=model_config,
            image=image,
            mask=mask,
            include_1024=include_1024,
            background_color=background_color,
        )

        return (conditioning, preprocessed_image)


@smart_isolated(env="trellis2", import_paths=[".", ".."], timeout=1800)  # 30 min for slow HR cascade
class Trellis2ImageToShape:
    """Generate 3D shape from conditioning using TRELLIS.2."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_config": ("TRELLIS2_MODEL_CONFIG", {"tooltip": "Model settings from Load TRELLIS.2 Models."}),
                "conditioning": ("TRELLIS2_CONDITIONING", {"tooltip": "Features from Get Conditioning node."}),
            },
            "optional": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "tooltip": "Random seed for 3D variation."}),
                # Sparse Structure Sampler
                "ss_guidance_strength": ("FLOAT", {"default": 7.5, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "CFG Scale for point cloud. Higher = closer to image."}),
                "ss_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 50, "step": 1, "tooltip": "Sampling steps for point cloud stage."}),
                # Shape SLat Sampler
                "shape_guidance_strength": ("FLOAT", {"default": 7.5, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "CFG Scale for SLat stage (determines mesh follow)."}),
                "shape_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 50, "step": 1, "tooltip": "Sampling steps for SLat stage."}),
                # VRAM Control
                "max_tokens": ("INT", {"default": 49152, "min": 16384, "max": 65536, "step": 4096, "tooltip": "Limit token count (prevents OOM). Increase if mesh is cutoff."}),
                "decimation_target": ("INT", {"default": 0, "min": 0, "max": 20000000, "step": 10000, "tooltip": "Simplify preview mesh to this face count (0=skip decimation)."}),
                "tiled_decoding": ("BOOLEAN", {"default": True, "tooltip": "Decode in spatial chunks. Highly recommended for 8GB/12GB cards or high resolutions."}),
                "tiled_decoding_threshold": ("INT", {"default": 10000, "min": 1024, "max": 100000, "step": 1024, "tooltip": "Minimum voxels to trigger tiling. Smaller = safer, slower."}),
            }
        }

    RETURN_TYPES = ("TRELLIS2_SHAPE_RESULT", "TRIMESH")
    RETURN_NAMES = ("shape_result", "mesh")
    FUNCTION = "generate"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Generate the initial 3D geometry (Sparse Structure) from an image.

This node performs the primary 'translation' from 2D pixels to 3D points.

Parameters:
- model_config: Connection to "Load TRELLIS.2 Models" node.
- conditioning: Features from "Get Conditioning" node.
- seed: Random seed. Different seeds produce slightly different geometry for the same image.
- ss_guidance_strength: CFG scale for the Point Cloud stage. Higher = closer to image, but can introduce noisy points.
- ss_sampling_steps: Diffusion steps for the Point Cloud stage. 12 is usually enough for high quality.
- shape_guidance_strength: CFG scale for the Structured Latent stage. Controls how well the mesh follow the points.
- shape_sampling_steps: Diffusion steps for the Structured Latent stage.
- max_tokens: OOM protection. Limits the complexity of the generated shape. Increase if high-res meshes are getting 'cut off'.
- decimation_target: If > 0, simplify the preview mesh to this face count. (0 = skip decimation).
- tiled_decoding: Process the final Mesh Conversion in small spatial blocks. ESSENTIAL for 8GB cards or high resolutions to avoid OOM.
- tiled_decoding_threshold: Minimum voxel density to trigger tiling. Smaller = safer (tiling starts earlier), Larger = faster.
"""
    def generate(
        self,
        model_config,
        conditioning,
        seed=0,
        ss_guidance_strength=7.5,
        ss_sampling_steps=12,
        shape_guidance_strength=7.5,
        shape_sampling_steps=12,
        max_tokens=49152,
        decimation_target=0,
        tiled_decoding=True,
        tiled_decoding_threshold=10000,
    ):
        # All heavy imports happen inside subprocess
        import trimesh as Trimesh
        try:
            from .utils.stages import run_shape_generation
        except ImportError:
            from utils.stages import run_shape_generation

        shape_result = run_shape_generation(
            model_config=model_config,
            conditioning=conditioning,
            seed=seed,
            ss_guidance_strength=ss_guidance_strength,
            ss_sampling_steps=ss_sampling_steps,
            shape_guidance_strength=shape_guidance_strength,
            shape_sampling_steps=shape_sampling_steps,
            max_num_tokens=max_tokens,
            decimation_target=decimation_target,
            tiled_threshold=tiled_decoding_threshold if tiled_decoding else 500000,
        )

        # Create trimesh from vertices/faces
        tri_mesh = Trimesh.Trimesh(
            vertices=shape_result['mesh_vertices'],
            faces=shape_result['mesh_faces'],
            process=False
        )

        return (shape_result, tri_mesh)


@smart_isolated(env="trellis2", import_paths=[".", ".."], timeout=1800)  # 30 min for safety
class Trellis2ShapeToTexturedMesh:
    """Generate PBR textured mesh from shape using TRELLIS.2."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_config": ("TRELLIS2_MODEL_CONFIG", {"tooltip": "Model settings from Load TRELLIS.2 Models."}),
                "conditioning": ("TRELLIS2_CONDITIONING", {"tooltip": "Features from Get Conditioning node."}),
                "shape_result": ("TRELLIS2_SHAPE_RESULT", {"tooltip": "Geometry from Image to Shape node."}),
            },
            "optional": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "tooltip": "Random seed for material/texture distribution."}),
                "tex_guidance_strength": ("FLOAT", {"default": 7.5, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "CFG Scale for materials. Higher = more detail."}),
                "tex_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 50, "step": 1, "tooltip": "Sampling steps for texture stage."}),
                "decimation_target": ("INT", {"default": 0, "min": 0, "max": 20000000, "step": 10000, "tooltip": "Simplify final mesh to this face count (0=skip decimation)."}),
                "pointcloud_downsample": ("INT", {"default": 10, "min": 1, "max": 100, "step": 1, "tooltip": "1/X reduction of visual dots for UI performance."}),
                "return_pointcloud": ("BOOLEAN", {"default": True, "tooltip": "Show colorful PBR dots in preview. Turn off if browser lags."}),
                "tiled_decoding": ("BOOLEAN", {"default": True, "tooltip": "Decode texture in chunks. Recommended for 8GB/12GB cards or high resolutions."}),
                "tiled_decoding_threshold": ("INT", {"default": 10000, "min": 1024, "max": 100000, "step": 1024, "tooltip": "Tiling start point. Smaller = safer, slower."}),
            }
        }

    RETURN_TYPES = ("TRIMESH", "TRELLIS2_VOXELGRID", "TRIMESH")
    RETURN_NAMES = ("trimesh", "voxelgrid", "pbr_pointcloud")
    FUNCTION = "generate"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Generate high-resolution PBR textures and surface details for a given shape.

This node 'paints' the 3D model with Base Color, Metallic, and Roughness maps.

Parameters:
- model_config: Connection to "Load TRELLIS.2 Models" node.
- conditioning: Features from "Get Conditioning" node.
- shape_result: The geometry produced by "Image to Shape".
- seed: Random seed. Specifically changes the texture pattern and material distribution.
- tex_guidance_strength: CFG scale for texture generation. Higher = more vibrant/detailed materials.
- tex_sampling_steps: Diffusion steps for texture generation.
- decimation_target: Simplifies the final high-res mesh to this face count. 500k-1M is recommended for high detail. (0 = skip decimation).
- pointcloud_downsample: factor to reduce preview pointcloud density. (e.g. 10 = show 10% of points). Helps UI performance.
- return_pointcloud: Toggle the visual 3D dots in the UI. Disable if your browser is lagging.
- tiled_decoding: Process the texture conversion in spatial blocks. ESSENTIAL for high resolutions to avoid OOM.
- tiled_decoding_threshold: Minimum voxel density to trigger tiling. Smaller = safer, Larger = faster.
"""
    def generate(
        self,
        model_config,
        conditioning,
        shape_result,
        seed=0,
        tex_guidance_strength=7.5,
        tex_sampling_steps=12,
        decimation_target=0,
        pointcloud_downsample=10,
        return_pointcloud=True,
        tiled_decoding=True,
        tiled_decoding_threshold=10000,
    ):
        # All heavy imports happen inside subprocess
        import numpy as np
        import trimesh as Trimesh
        try:
            from .utils.stages import run_texture_generation
        except ImportError:
            from utils.stages import run_texture_generation

        texture_result = run_texture_generation(
            model_config=model_config,
            conditioning=conditioning,
            shape_result=shape_result,
            seed=seed,
            tex_guidance_strength=tex_guidance_strength,
            tex_sampling_steps=tex_sampling_steps,
            decimation_target=decimation_target,
            tiled_threshold=tiled_decoding_threshold if tiled_decoding else 500000,
        )

        # Create trimesh from vertices/faces
        tri_mesh = Trimesh.Trimesh(
            vertices=texture_result['mesh_vertices'],
            faces=texture_result['mesh_faces'],
            process=False
        )

        # Create voxel grid dict for Rasterize PBR node
        voxel_grid = {
            'coords': texture_result['voxel_coords'],
            'attrs': texture_result['voxel_attrs'],
            'voxel_size': texture_result['voxel_size'],
            'layout': texture_result['pbr_layout'],
            'original_vertices': texture_result['original_vertices'],
            'original_faces': texture_result['original_faces'],
        }

        if not return_pointcloud:
            return (tri_mesh, voxel_grid, Trimesh.PointCloud(vertices=np.zeros((1, 3))))

        # Create debug point cloud
        coords = texture_result['voxel_coords']
        attrs = texture_result['voxel_attrs']
        voxel_size = texture_result['voxel_size']
        pbr_layout = texture_result['pbr_layout']

        # Downsample pointcloud to reduce IPC overhead
        if pointcloud_downsample > 1:
            indices = np.arange(0, len(coords), pointcloud_downsample)
            coords = coords[indices]
            attrs = attrs[indices]

        # Convert voxel indices to world positions
        point_positions = coords * voxel_size

        # Apply Y-up to Z-up conversion
        point_positions[:, 1], point_positions[:, 2] = (
            point_positions[:, 2].copy(),
            -point_positions[:, 1].copy()
        )

        # Convert attrs from [-1, 1] to [0, 1]
        attrs_normalized = (attrs + 1.0) * 0.5

        # For trimesh.PointCloud colors, use base_color RGB + alpha
        base_color_slice = pbr_layout.get('base_color', slice(0, 3))
        alpha_slice = pbr_layout.get('alpha', slice(5, 6))

        colors_rgb = (attrs_normalized[:, base_color_slice] * 255).clip(0, 255).astype(np.uint8)
        colors_alpha = (attrs_normalized[:, alpha_slice] * 255).clip(0, 255).astype(np.uint8)
        colors_rgba = np.concatenate([colors_rgb, colors_alpha], axis=1)

        pointcloud = Trimesh.PointCloud(
            vertices=point_positions,
            colors=colors_rgba
        )

        return (tri_mesh, voxel_grid, pointcloud)


class Trellis2RemoveBackground:
    """Remove background from image using BiRefNet (TRELLIS rembg).

    Note: This is NOT isolated because BiRefNet runs fine in main process
    and doesn't conflict with other packages.
    """

    _model = None  # Class-level cache

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image."}),
            },
            "optional": {
                "low_vram": ("BOOLEAN", {"default": True, "tooltip": "Offload BiRefNet to CPU when done. Saves VRAM for 3D."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "remove_background"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Extract the subject from an image using the BiRefNet (RMBG-2.0) model.

Produces the high-quality mask required by the "Get Conditioning" node.

Parameters:
- image: Input RGB image.
- low_vram: Move the background removal model to CPU RAM after use to free up VRAM for 3D generation.
"""

    def remove_background(self, image, low_vram=True):
        import gc
        import torch
        import numpy as np
        from PIL import Image

        import comfy.model_management as mm

        # Lazy import rembg from trellis2
        try:
            from ..trellis2.pipelines import rembg
        except ImportError:
            from trellis2.pipelines import rembg

        device = mm.get_torch_device()

        # Load or reuse cached model
        if Trellis2RemoveBackground._model is None:
            print("[TRELLIS2] Loading BiRefNet model for background removal...")
            Trellis2RemoveBackground._model = rembg.BiRefNet(model_name="briaai/RMBG-2.0")
            if not low_vram:
                Trellis2RemoveBackground._model.to(device)

        model = Trellis2RemoveBackground._model

        # Convert ComfyUI tensor to PIL
        if image.dim() == 4:
            img_np = (image[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        else:
            img_np = (image.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pil_image = Image.fromarray(img_np)

        print("[TRELLIS2] Removing background...")

        if low_vram:
            model.to(device)

        # Run BiRefNet - returns RGBA image
        output = model(pil_image)

        if low_vram:
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()

        # Extract mask from alpha channel
        output_np = np.array(output)
        mask_np = output_np[:, :, 3].astype(np.float32) / 255.0

        # Convert mask to ComfyUI format (B, H, W)
        mask_tensor = torch.tensor(mask_np).unsqueeze(0)

        print("[TRELLIS2] Background removed successfully")

        # Return original image + mask
        return (image, mask_tensor)


NODE_CLASS_MAPPINGS = {
    "Trellis2RemoveBackground": Trellis2RemoveBackground,
    "Trellis2GetConditioning": Trellis2GetConditioning,
    "Trellis2ImageToShape": Trellis2ImageToShape,
    "Trellis2ShapeToTexturedMesh": Trellis2ShapeToTexturedMesh,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Trellis2RemoveBackground": "TRELLIS.2 Remove Background",
    "Trellis2GetConditioning": "TRELLIS.2 Get Conditioning",
    "Trellis2ImageToShape": "TRELLIS.2 Image to Shape",
    "Trellis2ShapeToTexturedMesh": "TRELLIS.2 Shape to Textured Mesh",
}
