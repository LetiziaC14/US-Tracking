import numpy as np
import trimesh
from skimage.measure import marching_cubes, label
import os
from pathlib import Path
from voxelization_scaling import load_config, load_mask_from_image, stack_and_scale

def reconstruct_mesh(volume_3d, spacing, config):
    """
    Generates a 3D mesh from the volume using Marching Cubes.
    
    Args:
        volume_3d (np.ndarray): The stacked 3D binary mask (0s and 1s).
        spacing (tuple): The physical size of voxels (z, y, x) in mm.
        config (dict): The full configuration dictionary.
    """
    print("--- 3D RECONSTRUCTION (Marching Cubes) ---")
    
    mesh_cfg = config['meshing']
    io_cfg = config['input_output']
    
    # 1. Validate input volume and pick a safe level
    # 'level' is the threshold. Since we have binary masks (0 or 1), 0.5 is the perfect cutoff.
    # 'spacing' scales the mesh to real-world millimeters immediately.
    vmin = float(np.min(volume_3d))
    vmax = float(np.max(volume_3d))
    if vmin == vmax:
        print("ERROR: Volume is constant/empty; marching cubes needs a surface.")
        return

    # Report 3D connected components in the binary volume
    binary_vol = volume_3d > 0
    _, num_components = label(binary_vol, connectivity=1, return_num=True)
    print(f"Connected components (3D, 6-connected): {num_components}")

    # Find first slice index where a connection appears
    n_slices = binary_vol.shape[0]
    slice_components = []
    for z in range(n_slices):
        _, n2 = label(binary_vol[z], connectivity=1, return_num=True)
        slice_components.append(n2)

    first_bridge = None
    for z in range(n_slices - 1):
        if slice_components[z] >= 2 and slice_components[z + 1] >= 2:
            _, n_pair = label(binary_vol[z:z + 2], connectivity=1, return_num=True)
            if n_pair == 1:
                first_bridge = z
                break

    if first_bridge is not None:
        print(f"Bridge appears between slices {first_bridge} and {first_bridge + 1} (0-based).")
    else:
        first_single = next((i for i, n in enumerate(slice_components) if n == 1), None)
        if first_single is not None:
            print(f"Single component inside slice {first_single} (0-based).")
        else:
            print("No 1-slice or 2-slice bridge detected.")

    level = float(mesh_cfg['level'])
    if not (vmin < level < vmax):
        level = (vmin + vmax) / 2.0
        print(f"WARNING: level outside data range; using {level:.4f} instead.")

    print(f"Running Marching Cubes (Level={level})...")
    
    try:
        verts, faces, normals, values = marching_cubes(
            volume_3d.astype(np.float32),
            level=level,
            spacing=spacing
        )
    except RuntimeError as e:
        print(f"ERROR: Marching Cubes failed. Is the volume empty? {e}")
        return
    except ValueError as e:
        print(f"ERROR: {e}. (Did you provide a 3D array?)")
        return

    print(f"  -> Generated {len(verts)} vertices and {len(faces)} faces.")

    # 2. Create Mesh Object
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)

    # 3. Smoothing (Optional but Recommended)
    # Binary masks create "Minecraft-like" steps. Laplacian smoothing fixes this.
    iterations = mesh_cfg.get('smoothing_iterations', 0)
    if iterations > 0:
        print(f"Smoothing mesh ({iterations} iterations)...")
        trimesh.smoothing.filter_laplacian(mesh, iterations=iterations)

    # 4. Save to Disk
    output_path = io_cfg['output_mesh_path']
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Saving to {output_path}...")
    mesh.export(output_path)
    print("Reconstruction Complete!")
    print("Orientation: front is in the positive Z direction.")

# ==========================================
# EXAMPLE INTEGRATION
# ==========================================
if __name__ == "__main__":
    # 1. Load Config
    try:
        config = load_config("config.json")
    except FileNotFoundError:
        print("ERROR: config.json not found.")
        exit()

    # 2. Load real masks and build volume + spacing
    phys_params = config['physical_parameters']
    mask_cfg = config.get('mask_extraction', {})
    mask_files = sorted(Path("segmentation/cvc").glob("*_pred_mask.png"))
    if not mask_files:
        print("ERROR: No mask files found in ./segmentation/cvc")
        exit()

    debug_masks = bool(mask_cfg.get("debug", False))
    frames = [
        load_mask_from_image(p, mask_cfg, debug=(debug_masks and i == 0))
        for i, p in enumerate(mask_files)
    ]

    vol, spacing = stack_and_scale(frames, phys_params)

    # 3. Run Reconstruction
    reconstruct_mesh(vol, spacing, config)
