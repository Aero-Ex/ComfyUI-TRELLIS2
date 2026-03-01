"""Multi-image conditioning nodes for TRELLIS.2 Image-to-3D generation.

Provides nodes that accept multiple images as input for improved 3D generation.
"""

try:
    from .utils.isolation import smart_isolated
except ImportError:
    from utils.isolation import smart_isolated


@smart_isolated(env="trellis2", import_paths=[".", ".."])
class Trellis2MultiImageConditioning:
    """Extract conditioning from multiple images for multi-view 3D generation."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_config": ("TRELLIS2_MODEL_CONFIG", {"tooltip": "Model settings from Load TRELLIS.2 Models."}),
                "images": ("IMAGE", {"tooltip": "Batched images of the same object from different angles."}),
                "masks": ("MASK", {"tooltip": "Batched masks for the input images."}),
                "include_1024": ("BOOLEAN", {"default": True, "tooltip": "Pre-compute features for high-res modes."}),
                "background_color": (["black", "gray", "white"], {"default": "black", "tooltip": "Fills background for the multi-view batch."}),
            },
        }

    RETURN_TYPES = ("TRELLIS2_MULTI_CONDITIONING", "IMAGE")
    RETURN_NAMES = ("conditioning", "preprocessed_images")
    FUNCTION = "get_conditioning"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Extract semantic features from multiple images of the same object to improve 3D consistency.

Parameters:
- model_config: Connection to "Load TRELLIS.2 Models" node.
- images: A batch of images of the same object from different angles.
- masks: A batch of masks corresponding to the input images.
- include_1024: Pre-computes features for the 1024/1536 resolution modes. 
- background_color: Color to fill the background. Black is recommended.
"""

    def get_conditioning(self, model_config, images, masks, include_1024=True, background_color="black"):
        try:
            from .utils.stages import run_multi_conditioning
        except ImportError:
            from utils.stages import run_multi_conditioning

        conditioning, preprocessed_images = run_multi_conditioning(
            model_config=model_config,
            images=images,
            masks=masks,
            include_1024=include_1024,
            background_color=background_color,
        )

        return (conditioning, preprocessed_images)


@smart_isolated(env="trellis2", import_paths=[".", ".."], timeout=1800)
class Trellis2MultiImageToShape:
    """Generate 3D shape from multiple conditioning images using TRELLIS.2."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_config": ("TRELLIS2_MODEL_CONFIG", {"tooltip": "Model settings from Load TRELLIS.2 Models."}),
                "conditioning": ("TRELLIS2_MULTI_CONDITIONING", {"tooltip": "Features from Multi-Image Conditioning node."}),
            },
            "optional": {
                "mode": (["stochastic", "multidiffusion"], {
                    "default": "stochastic",
                    "tooltip": "stochastic: Randomly picks 1 angle per step (Fast). multidiffusion: Blends all angles (High Quality/Slow)."
                }),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "tooltip": "Random seed for 3D variation."}),
                "ss_guidance_strength": ("FLOAT", {"default": 7.5, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "CFG Scale for point cloud generation."}),
                "ss_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 50, "step": 1, "tooltip": "Sampling steps for point cloud."}),
                "shape_guidance_strength": ("FLOAT", {"default": 7.5, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "CFG Scale for SLat stage."}),
                "shape_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 50, "step": 1, "tooltip": "Sampling steps for SLat stage."}),
                "max_tokens": ("INT", {"default": 49152, "min": 16384, "max": 65536, "step": 4096, "tooltip": "Limit token count (prevents OOM)."}),
                "tiled_decoding": ("BOOLEAN", {"default": True, "tooltip": "Decode in spatial chunks to save VRAM. Highly recommended for 8GB/12GB cards."}),
                "tiled_decoding_threshold": ("INT", {"default": 10000, "min": 1024, "max": 100000, "step": 1024, "tooltip": "Tiling start point. Smaller = safer, slower."}),
            }
        }

    RETURN_TYPES = ("TRELLIS2_SHAPE_RESULT", "TRIMESH")
    RETURN_NAMES = ("shape_result", "mesh")
    FUNCTION = "generate"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Generate 3D shape geometry combining information from multiple reference images.

Parameters:
- model_config: Connection to "Load TRELLIS.2 Models" node.
- conditioning: Features from "Multi-Image Conditioning" node.
- mode:
    * stochastic: Randomly selects an image for each sampling step. Fast and uses standard memory.
    * multidiffusion: Calculates guidance from ALL images simultaneously. Higher quality and consistency, but multiplication of processing time.
- seed: Random seed for 3D variation.
- ss_*: Sparse structure (point cloud) sampling settings.
- shape_*: Shape latent sampling settings.
- max_tokens: Complexity limit for generation.
- tiled_decoding: Process Mesh Conversion in chunks to save VRAM.
- tiled_decoding_threshold: Minimum density to trigger tiling.
"""

    def generate(
        self,
        model_config,
        conditioning,
        mode="stochastic",
        seed=0,
        ss_guidance_strength=7.5,
        ss_sampling_steps=12,
        shape_guidance_strength=7.5,
        shape_sampling_steps=12,
        max_tokens=49152,
        tiled_decoding=True,
        tiled_decoding_threshold=10000,
    ):
        import trimesh as Trimesh
        try:
            from .utils.stages import run_multi_image_shape_generation
        except ImportError:
            from utils.stages import run_multi_image_shape_generation

        shape_result = run_multi_image_shape_generation(
            model_config=model_config,
            conditioning=conditioning,
            mode=mode,
            seed=seed,
            ss_guidance_strength=ss_guidance_strength,
            ss_sampling_steps=ss_sampling_steps,
            shape_guidance_strength=shape_guidance_strength,
            shape_sampling_steps=shape_sampling_steps,
            max_num_tokens=max_tokens,
            tiled_threshold=tiled_decoding_threshold if tiled_decoding else 500000,
        )

        # Create trimesh from vertices/faces
        tri_mesh = Trimesh.Trimesh(
            vertices=shape_result['mesh_vertices'],
            faces=shape_result['mesh_faces'],
            process=False
        )

        return (shape_result, tri_mesh)


@smart_isolated(env="trellis2", import_paths=[".", ".."], timeout=1800)
class Trellis2MultiImageToTexturedMesh:
    """Generate PBR textured mesh from shape using multiple conditioning images."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model_config": ("TRELLIS2_MODEL_CONFIG", {"tooltip": "Model settings from Load TRELLIS.2 Models."}),
                "conditioning": ("TRELLIS2_MULTI_CONDITIONING", {"tooltip": "Features from Multi-Image Conditioning node."}),
                "shape_result": ("TRELLIS2_SHAPE_RESULT", {"tooltip": "Geometry from Multi-Image to Shape node."}),
            },
            "optional": {
                "mode": (["stochastic", "multidiffusion"], {
                    "default": "stochastic",
                    "tooltip": "stochastic: Fast view switching. multidiffusion: High-quality multi-view averaging."
                }),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "tooltip": "Random seed for material distribution."}),
                "tex_guidance_strength": ("FLOAT", {"default": 7.5, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "CFG Scale for materials."}),
                "tex_sampling_steps": ("INT", {"default": 12, "min": 1, "max": 50, "step": 1, "tooltip": "Sampling steps for texture stage."}),
                "decimation_target": ("INT", {"default": 0, "min": 0, "max": 20000000, "step": 10000, "tooltip": "Simplify final mesh to this face count (0=skip decimation)."}),
                "tiled_decoding": ("BOOLEAN", {"default": True, "tooltip": "Decode texture in chunks. Recommended for 8GB/12GB cards or high resolutions."}),
                "tiled_decoding_threshold": ("INT", {"default": 10000, "min": 1024, "max": 100000, "step": 1024, "tooltip": "Tiling start point. Smaller = safer, slower."}),
            }
        }

    RETURN_TYPES = ("TRIMESH", "TRELLIS2_VOXELGRID", "TRIMESH")
    RETURN_NAMES = ("trimesh", "voxelgrid", "pbr_pointcloud")
    FUNCTION = "generate"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Generate high-resolution PBR textures using multiple reference images to fix occlusions and gaps.

Parameters:
- model_config: Connection to "Load TRELLIS.2 Models" node.
- conditioning: Features from "Multi-Image Conditioning" node.
- shape_result: The geometry produced by "Multi-Image to Shape".
- mode: 
    * stochastic: Fast view-switching.
    * multidiffusion: High-quality multi-view averaging.
- seed: Random seed for texture variation.
- tex_*: Texture sampling settings.
- decimation_target: Simplifies the final mesh to this face count. 500k-1M is recommended for high detail. (0 = skip decimation).
- tiled_decoding: ESSENTIAL for high resolutions to avoid VRAM crashes.
- tiled_decoding_threshold: Density limit for tiling.
"""

    def generate(
        self,
        model_config,
        conditioning,
        shape_result,
        mode="stochastic",
        seed=0,
        tex_guidance_strength=7.5,
        tex_sampling_steps=12,
        decimation_target=0,
        tiled_decoding=True,
        tiled_decoding_threshold=10000,
    ):
        import numpy as np
        import trimesh as Trimesh
        try:
            from .utils.stages import run_multi_image_texture_generation
        except ImportError:
            from utils.stages import run_multi_image_texture_generation

        texture_result = run_multi_image_texture_generation(
            model_config=model_config,
            conditioning=conditioning,
            shape_result=shape_result,
            mode=mode,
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

        # Create debug point cloud
        coords = texture_result['voxel_coords']
        attrs = texture_result['voxel_attrs']
        voxel_size = texture_result['voxel_size']
        pbr_layout = texture_result['pbr_layout']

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


NODE_CLASS_MAPPINGS = {
    "Trellis2MultiImageConditioning": Trellis2MultiImageConditioning,
    "Trellis2MultiImageToShape": Trellis2MultiImageToShape,
    "Trellis2MultiImageToTexturedMesh": Trellis2MultiImageToTexturedMesh,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Trellis2MultiImageConditioning": "TRELLIS.2 Multi-Image Conditioning",
    "Trellis2MultiImageToShape": "TRELLIS.2 Multi-Image to Shape",
    "Trellis2MultiImageToTexturedMesh": "TRELLIS.2 Multi-Image to Textured Mesh",
}
