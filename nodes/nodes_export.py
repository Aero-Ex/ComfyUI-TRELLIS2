"""Export nodes for TRELLIS.2 3D meshes."""
import os
import sys
import logging
import numpy as np
from datetime import datetime

import folder_paths

try:
    from .utils.isolation import smart_isolated
except ImportError:
    from utils.isolation import smart_isolated

# Create logger for non-isolated classes (can't use relative import due to isolated subprocess)
logger = logging.getLogger("[TRELLIS2]")


@smart_isolated(env="trellis2", import_paths=[".", ".."])
class Trellis2ExportGLB:
    """Export TRELLIS.2 mesh to GLB format with PBR textures from voxel data."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "trimesh": ("TRIMESH", {"tooltip": "Mesh geometry to export."}),
                "voxelgrid": ("TRELLIS2_VOXELGRID", {"tooltip": "Voxel data containing PBR colors/materials."}),
            },
            "optional": {
                "decimation_target": ("INT", {"default": 500000, "min": 10000, "max": 2000000, "step": 10000, "tooltip": "Target face count for final mesh. Lower = smaller file."}),
                "texture_size": ("INT", {"default": 2048, "min": 512, "max": 4096, "step": 512, "tooltip": "Resolution of baked PBR maps (BaseColor, Metal, Rough)."}),
                "remesh": ("BOOLEAN", {"default": True, "tooltip": "Fix mesh topology and make manifold using Dual-Contouring."}),
                "remesh_pre_simplify_factor": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "Simplify to (Factor * Target) before remeshing to save VRAM. 0 = auto(3.0)."}),
                "tiled_simplification": ("BOOLEAN", {"default": False, "tooltip": "Process remeshing in cubes. Required for 1536+ res or low VRAM."}),
                "tiles_per_dim": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1, "tooltip": "Splits per axis. Higher = less VRAM but slower. Total patches = N^3."}),
                "filename_prefix": ("STRING", {"default": "trellis2", "tooltip": "Output filename prefix."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("glb_path",)
    FUNCTION = "export"
    CATEGORY = "TRELLIS2"
    OUTPUT_NODE = True
    DESCRIPTION = """
Export the 3D generation to a standard GLB file with full PBR textures.

This node performs the final conversion from raw voxels to a usable 3D model.

Parameters:
- trimesh: The 3D geometry from the generation node.
- voxelgrid: The PBR attribute data from the generation node.
- decimation_target: Final target count for mesh faces. (e.g. 500k is high detail, 50k is optimized for web).
- texture_size: Resolution of the baked PBR maps (BaseColor, Metal, Rough). 2048 is standard.
- remesh: If True, applies Dual-Contouring remeshing to fix topological errors and 'manifold-ness'. Highly recommended.
- remesh_pre_simplify_factor: Caps the geometry complexity BEFORE remeshing to prevent VRAM spikes. (Face Count = factor * decimation_target). Set to 0 for auto(3.0).
- tiled_simplification: Process remeshing in small 3D cubes. ESSENTIAL for extreme resolutions (1536+) or dense meshes to avoid Crashing/OOM.
- tiles_per_dim: Number of cubes per axis. Total cubes = N^3 (e.g. 2 = 8 cubes). 2 or 3 is usually enough.
- filename_prefix: The name for your exported file.
"""

    def export(self, trimesh, voxelgrid, decimation_target=500000, texture_size=2048, remesh=True, remesh_pre_simplify_factor=3.0, tiled_simplification=False, tiles_per_dim=2, filename_prefix="trellis2"):
        import torch
        import o_voxel

        # Check if voxelgrid has PBR attributes
        if 'attrs' not in voxelgrid:
            raise ValueError("VoxelGrid does not have PBR attributes. Use a voxelgrid from TRELLIS.2 generation.")

        print(f"[TRELLIS2] Exporting GLB (decimation={decimation_target}, texture={texture_size}, remesh={remesh}, pre_simplify={remesh_pre_simplify_factor}, tiled={tiled_simplification})")

        # Get tensors from dict
        device = torch.device('cuda')
        vertices = voxelgrid['original_vertices']
        if isinstance(vertices, np.ndarray):
            vertices = torch.from_numpy(vertices)
        vertices = vertices.to(device)

        faces = voxelgrid['original_faces']
        if isinstance(faces, np.ndarray):
            faces = torch.from_numpy(faces)
        faces = faces.to(device)

        attr_volume = voxelgrid['attrs']
        if isinstance(attr_volume, np.ndarray):
            attr_volume = torch.from_numpy(attr_volume)
        attr_volume = attr_volume.to(device)

        coords = voxelgrid['coords']
        if isinstance(coords, np.ndarray):
            coords = torch.from_numpy(coords)
        coords = coords.to(device)

        # Generate GLB using o_voxel
        # Robustly handle different versions of o_voxel library
        import inspect
        to_glb_fn = o_voxel.postprocess.to_glb
        sig = inspect.signature(to_glb_fn)
        
        glb_kwargs = {
            "vertices": vertices,
            "faces": faces,
            "attr_volume": attr_volume,
            "coords": coords,
            "attr_layout": voxelgrid['layout'],
            "voxel_size": voxelgrid['voxel_size'],
            "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            "decimation_target": decimation_target,
            "texture_size": texture_size,
            "remesh": remesh,
            "remesh_band": 1,
            "remesh_project": 0,
            "use_tqdm": True,
        }
        
        # New optimization parameters added in recent o-voxel versions
        opt_params = {
            "remesh_pre_simplify": remesh_pre_simplify_factor,
            "remesh_tiled": tiled_simplification,
            "remesh_tiles": tiles_per_dim,
        }
        
        for param, value in opt_params.items():
            if param in sig.parameters:
                glb_kwargs[param] = value
            else:
                print(f"[TRELLIS2-WARNING] Library mismatch: o-voxel version too old for '{param}'. Memory optimizations will be skipped.")

        # Generate filename with timestamp
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        filename = f"{filename_prefix}_{timestamp}.glb"

        # Save to output folder
        output_dir = folder_paths.get_output_directory()
        output_path = os.path.join(output_dir, filename)

        if coords.shape[0] == 0:
            print(f"[TRELLIS2-WARNING] No voxels generated in texture stage. Exporting mesh without PBR attributes to avoid crash.")
            import trimesh
            mesh = trimesh.Trimesh(vertices=vertices.cpu().numpy(), faces=faces.cpu().numpy())
            mesh.export(output_path)
            print(f"[TRELLIS2] GLB (untextured) exported to: {str(output_path)}")
            return (str(output_path),)

        glb = to_glb_fn(**glb_kwargs)

        glb.export(output_path, extension_webp=False)

        print(f"[TRELLIS2] GLB exported to: {output_path}")

        torch.cuda.empty_cache()

        return (output_path,)


class Trellis2RenderPreview:
    """Render preview images of a mesh.

    Note: This is NOT isolated because pyrender runs on CPU.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "trimesh": ("TRIMESH", {"tooltip": "Mesh to render."}),
            },
            "optional": {
                "num_views": ("INT", {"default": 8, "min": 1, "max": 36, "step": 1, "tooltip": "Number of angles to render for the image batch."}),
                "resolution": ("INT", {"default": 512, "min": 256, "max": 2048, "step": 128, "tooltip": "Image height/width."}),
                "render_mode": (["normal", "clay", "base_color"], {"default": "normal", "tooltip": "normal: Shaded PBR. clay: No texture. base_color: Raw texture."}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("preview_images",)
    FUNCTION = "render"
    CATEGORY = "TRELLIS2"
    DESCRIPTION = """
Render a series of preview images from different angles around the object.

Parameters:
- trimesh: The input 3D mesh.
- num_views: Total number of images to render in a 360-degree circle.
- resolution: Resolution of each rendered image.
- render_mode:
    * normal: Realistic shaded view with PBR materials.
    * clay: Gray material focused on showing the mesh structure/sculpt.
    * base_color: Shows the raw texture without lighting.
"""

    def render(self, trimesh, num_views=8, resolution=512, render_mode="normal"):
        import torch
        import pyrender
        import math

        logger.info(f"Rendering {num_views} preview images at {resolution}px")

        # Create pyrender scene
        scene = pyrender.Scene(bg_color=[0.1, 0.1, 0.1, 1.0])

        # Create mesh for pyrender
        mesh = pyrender.Mesh.from_trimesh(trimesh)
        scene.add(mesh)

        # Setup camera
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 5.0)

        # Calculate camera distance based on mesh bounds
        bounds = trimesh.bounds
        center = (bounds[0] + bounds[1]) / 2
        extent = np.linalg.norm(bounds[1] - bounds[0])
        distance = extent * 2.0

        # Render from multiple views
        frames = []
        renderer = pyrender.OffscreenRenderer(resolution, resolution)

        for i in range(num_views):
            angle = 2 * math.pi * i / num_views

            # Camera position
            cam_pos = np.array([
                center[0] + distance * math.sin(angle),
                center[1] + 0.3 * distance,
                center[2] + distance * math.cos(angle)
            ])

            # Look at center
            forward = center - cam_pos
            forward = forward / np.linalg.norm(forward)
            right = np.cross(forward, np.array([0, 1, 0]))
            right = right / np.linalg.norm(right)
            up = np.cross(right, forward)

            camera_pose = np.eye(4)
            camera_pose[:3, 0] = right
            camera_pose[:3, 1] = up
            camera_pose[:3, 2] = -forward
            camera_pose[:3, 3] = cam_pos

            # Add camera to scene
            cam_node = scene.add(camera, pose=camera_pose)

            # Add light
            light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
            light_node = scene.add(light, pose=camera_pose)

            # Render
            color, _ = renderer.render(scene)
            frames.append(color)

            # Remove camera and light for next view
            scene.remove_node(cam_node)
            scene.remove_node(light_node)

        renderer.delete()

        # Convert to tensor batch [N, H, W, C]
        frames_np = np.stack(frames, axis=0)
        frames_tensor = torch.from_numpy(frames_np).float() / 255.0

        return (frames_tensor,)


class Trellis2RenderVideo:
    """Render a rotating video of the mesh.

    Note: This is NOT isolated because pyrender runs on CPU.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "trimesh": ("TRIMESH", {"tooltip": "Mesh to render."}),
            },
            "optional": {
                "num_frames": ("INT", {"default": 60, "min": 10, "max": 360, "step": 10, "tooltip": "Total frames in the 360 degree rotation."}),
                "fps": ("INT", {"default": 15, "min": 1, "max": 60, "step": 1, "tooltip": "Playback speed."}),
                "resolution": ("INT", {"default": 512, "min": 256, "max": 2048, "step": 128, "tooltip": "Video height/width."}),
                "filename_prefix": ("STRING", {"default": "trellis2_video", "tooltip": "Output filename prefix."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "render_video"
    CATEGORY = "TRELLIS2"
    OUTPUT_NODE = True
    DESCRIPTION = """
Save a rotating 360-degree MP4 video of your generated 3D object.

Parameters:
- trimesh: The input 3D mesh.
- num_frames: Total length of the video in frames.
- fps: Speed of the playback (frames per second).
- resolution: Resolution of the video.
- filename_prefix: The name for your exported video.
"""

    def render_video(self, trimesh, num_frames=60, fps=15, resolution=512, filename_prefix="trellis2_video"):
        import torch
        import pyrender
        import imageio
        import math

        logger.info(f"Rendering video ({num_frames} frames at {fps}fps)...")

        # Create pyrender scene
        scene = pyrender.Scene(bg_color=[0.1, 0.1, 0.1, 1.0])

        # Create mesh for pyrender
        pyrender_mesh = pyrender.Mesh.from_trimesh(trimesh)
        scene.add(pyrender_mesh)

        # Setup camera
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 5.0)

        # Calculate camera distance
        bounds = trimesh.bounds
        center = (bounds[0] + bounds[1]) / 2
        extent = np.linalg.norm(bounds[1] - bounds[0])
        distance = extent * 2.0

        # Render frames
        frames = []
        renderer = pyrender.OffscreenRenderer(resolution, resolution)

        for i in range(num_frames):
            angle = 2 * math.pi * i / num_frames

            cam_pos = np.array([
                center[0] + distance * math.sin(angle),
                center[1] + 0.3 * distance,
                center[2] + distance * math.cos(angle)
            ])

            forward = center - cam_pos
            forward = forward / np.linalg.norm(forward)
            right = np.cross(forward, np.array([0, 1, 0]))
            right = right / np.linalg.norm(right)
            up = np.cross(right, forward)

            camera_pose = np.eye(4)
            camera_pose[:3, 0] = right
            camera_pose[:3, 1] = up
            camera_pose[:3, 2] = -forward
            camera_pose[:3, 3] = cam_pos

            cam_node = scene.add(camera, pose=camera_pose)
            light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
            light_node = scene.add(light, pose=camera_pose)

            color, _ = renderer.render(scene)
            frames.append(color)

            scene.remove_node(cam_node)
            scene.remove_node(light_node)

        renderer.delete()

        # Generate filename
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        filename = f"{filename_prefix}_{timestamp}.mp4"

        # Save to output folder
        output_dir = folder_paths.get_output_directory()
        output_path = os.path.join(output_dir, filename)

        imageio.mimsave(output_path, frames, fps=fps)

        logger.info(f"Video saved to: {output_path}")

        torch.cuda.empty_cache()

        return (output_path,)


NODE_CLASS_MAPPINGS = {
    "Trellis2ExportGLB": Trellis2ExportGLB,
    "Trellis2RenderPreview": Trellis2RenderPreview,
    "Trellis2RenderVideo": Trellis2RenderVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Trellis2ExportGLB": "TRELLIS.2 Export GLB",
    "Trellis2RenderPreview": "TRELLIS.2 Render Preview",
    "Trellis2RenderVideo": "TRELLIS.2 Render Video",
}
