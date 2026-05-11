import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyvista as pv
from scipy import ndimage as ndi

# ---------------------------------------------------------
# FUNZIONI DI UTILITA' MATEMATICA E FILTRAGGIO
# ---------------------------------------------------------
def _normalize_window_size(window_size: int) -> int:
    w = int(window_size)
    if w < 1: w = 1
    if w % 2 == 0: w += 1
    return w

def _wrap_deg(values_deg: np.ndarray) -> np.ndarray:
    return ((values_deg + 180.0) % 360.0) - 180.0

def _ema_filter(values: np.ndarray, alpha: float) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0 or alpha <= 0.0 or alpha >= 1.0:
        return vals
    out = np.empty_like(vals)
    out[0] = vals[0]
    for i in range(1, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return out

def _smooth_linear(values: np.ndarray, window: int, ema_alpha: float = 0.0) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if window <= 1:
        return _ema_filter(vals, ema_alpha)
    median = pd.Series(vals).rolling(window=window, center=True, min_periods=1).median()
    mean = median.rolling(window=window, center=True, min_periods=1).mean().to_numpy(dtype=float)
    return _ema_filter(mean, ema_alpha)

def _smooth_angle_deg(values: np.ndarray, window: int, ema_alpha: float = 0.0) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if window <= 1:
        return _wrap_deg(_ema_filter(vals, ema_alpha))
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(vals)))
    median = pd.Series(unwrapped).rolling(window=window, center=True, min_periods=1).median()
    smoothed = median.rolling(window=window, center=True, min_periods=1).mean().to_numpy(dtype=float)
    return _wrap_deg(_ema_filter(smoothed, ema_alpha))

def _limit_step(values: np.ndarray, max_step_deg: float) -> np.ndarray:
    vals = np.asarray(values, dtype=float).copy()
    if max_step_deg <= 0 or len(vals) < 2:
        return vals
    for i in range(1, len(vals)):
        delta = vals[i] - vals[i - 1]
        if delta > max_step_deg: vals[i] = vals[i - 1] + max_step_deg
        elif delta < -max_step_deg: vals[i] = vals[i - 1] - max_step_deg
    return vals

def _stabilize_roll_deg(roll_deg: np.ndarray, gain: float, max_abs_deg: float, baseline_frames: int) -> np.ndarray:
    vals = np.asarray(roll_deg, dtype=float).copy()
    if len(vals) == 0: return vals
    n0 = max(1, min(int(baseline_frames), len(vals)))
    baseline = float(np.nanmedian(vals[:n0]))
    vals = _wrap_deg(vals - baseline) * float(gain)
    if max_abs_deg > 0:
        vals = np.clip(vals, -float(max_abs_deg), float(max_abs_deg))
    return vals

def _max_abs_delta(values: np.ndarray) -> float:
    if len(values) < 2: return 0.0
    return float(np.max(np.abs(np.diff(values))))

def _rodrigues_rotate(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Ruota un vettore attorno a un asse unitario con formula di Rodrigues."""
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    return v * c + np.cross(axis, v) * s + axis * (np.dot(axis, v) * (1.0 - c))

def _frame_basis_from_angles(pitch_deg: float, yaw_deg: float, roll_deg: float):
    """
    Costruisce una base ortonormale locale (u, v, f):
    - f: asse di avanzamento sonda (coerente con odometry.py)
    - u/v: assi del piano immagine ruotati col roll.
    """
    p = np.deg2rad(float(pitch_deg))
    y = np.deg2rad(float(yaw_deg))
    r = np.deg2rad(float(roll_deg))

    f = np.array(
        [
            np.sin(p),
            np.cos(p) * np.sin(y),
            np.cos(p) * np.cos(y),
        ],
        dtype=np.float64,
    )
    n = np.linalg.norm(f)
    if not np.isfinite(n) or n < 1e-12:
        f = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        f = f / n

    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(f, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    u = np.cross(ref, f)
    un = np.linalg.norm(u)
    if not np.isfinite(un) or un < 1e-12:
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        u = u / un
    v = np.cross(f, u)
    vn = np.linalg.norm(v)
    if not np.isfinite(vn) or vn < 1e-12:
        v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        v = v / vn

    if abs(r) > 1e-12:
        u = _rodrigues_rotate(u, f, r)
        v = _rodrigues_rotate(v, f, r)

    return u, v, f

def _build_warped_volume_from_odometry(
    masks_2d: list[np.ndarray],
    sampled_indices: list[int],
    pos_x: np.ndarray,
    pos_y: np.ndarray,
    pos_z: np.ndarray,
    pitch_deg: np.ndarray,
    yaw_deg: np.ndarray,
    roll_deg: np.ndarray,
    mm_per_pixel_x: float,
    mm_per_pixel_z: float,
    frame_size_gain: float,
    voxel_size_mm: float,
    max_grid_dim: int,
    close_iterations: int,
):
    """
    Warping geometrico: proietta i pixel foreground di ogni slice nel mondo 3D
    usando posizione + orientazione, poi voxelizza in griglia isotropa.
    """
    if not masks_2d or not sampled_indices:
        raise ValueError("Nessuna maschera disponibile per warping odometrico.")

    h_px, w_px = masks_2d[0].shape
    cx = (w_px - 1) * 0.5
    cy = (h_px - 1) * 0.5
    sx = float(mm_per_pixel_x) * float(frame_size_gain)
    sy = float(mm_per_pixel_z) * float(frame_size_gain)

    world_chunks = []
    for local_i, frame_idx in enumerate(sampled_indices):
        mask = masks_2d[local_i]
        coords = np.argwhere(mask > 0)
        if coords.size == 0:
            continue

        rows = coords[:, 0].astype(np.float64)
        cols = coords[:, 1].astype(np.float64)
        col_off = (cols - cx) * sx
        row_off = (rows - cy) * sy

        u, v, _ = _frame_basis_from_angles(
            pitch_deg[frame_idx], yaw_deg[frame_idx], roll_deg[frame_idx]
        )
        origin = np.array(
            [pos_x[frame_idx], pos_y[frame_idx], pos_z[frame_idx]],
            dtype=np.float64,
        )

        world = origin[None, :] + col_off[:, None] * u[None, :] + row_off[:, None] * v[None, :]
        world_chunks.append(world.astype(np.float32))

    if not world_chunks:
        raise ValueError("Warping odometrico: nessun punto foreground proiettato.")

    world_points = np.concatenate(world_chunks, axis=0).astype(np.float64)
    pmin = world_points.min(axis=0)
    pmax = world_points.max(axis=0)
    extent = np.maximum(pmax - pmin, 1e-6)

    voxel = max(float(voxel_size_mm), 1e-3)
    dims = np.ceil(extent / voxel).astype(int) + 3
    max_dim = max(64, int(max_grid_dim))
    if int(np.max(dims)) > max_dim:
        scale = float(np.max(dims)) / float(max_dim)
        voxel *= scale
        dims = np.ceil(extent / voxel).astype(int) + 3
        logging.info(f"Warping odometrico: voxel aumentato a {voxel:.4f} mm per limitare la griglia.")

    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    volume = np.zeros((nz, ny, nx), dtype=np.uint8)
    origin = pmin - voxel

    idx = np.floor((world_points - origin[None, :]) / voxel).astype(np.int64)
    ix = np.clip(idx[:, 0], 0, nx - 1)
    iy = np.clip(idx[:, 1], 0, ny - 1)
    iz = np.clip(idx[:, 2], 0, nz - 1)
    volume[iz, iy, ix] = 1

    if close_iterations > 0:
        volume = ndi.binary_closing(volume > 0, iterations=int(close_iterations)).astype(np.uint8)

    return volume, (voxel, voxel, voxel), (float(origin[0]), float(origin[1]), float(origin[2]))

def _align_mesh_longest_axis_to_x(mesh: pv.PolyData) -> pv.PolyData:
    """
    Ruota la mesh in modo che il suo asse principale (PCA) sia allineato all'asse X.
    """
    if mesh.n_points < 3:
        return mesh

    points = np.asarray(mesh.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        return mesh

    center = points.mean(axis=0)
    centered = points - center
    cov = centered.T @ centered / max(1, centered.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]

    norm = np.linalg.norm(principal)
    if not np.isfinite(norm) or norm < 1e-12:
        return mesh
    principal = principal / norm
    target = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    dot = float(np.clip(np.dot(principal, target), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return mesh

    if dot < -1.0 + 1e-8:
        axis = np.cross(principal, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(principal, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        angle = np.pi
    else:
        axis = np.cross(principal, target)
        angle = float(np.arccos(dot))

    axis_norm = np.linalg.norm(axis)
    if not np.isfinite(axis_norm) or axis_norm < 1e-12:
        return mesh
    axis = axis / axis_norm

    # Formula di Rodrigues per matrice di rotazione 3x3.
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    I = np.eye(3, dtype=np.float64)
    R = I + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

    rotated_points = centered @ R.T + center
    mesh_out = mesh.copy(deep=True)
    mesh_out.points = rotated_points.astype(np.float32)
    return mesh_out

def _pin_mesh_yz_min_to_zero(mesh: pv.PolyData) -> pv.PolyData:
    """
    Trasla la mesh in modo che ymin=0 e zmin=0, mantenendo invariata x.
    """
    if mesh.n_points < 1:
        return mesh
    points = np.asarray(mesh.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        return mesh
    y_min = float(np.min(points[:, 1]))
    z_min = float(np.min(points[:, 2]))
    out = mesh.copy(deep=True)
    shifted = points.copy()
    shifted[:, 1] -= y_min
    shifted[:, 2] -= z_min
    out.points = shifted.astype(np.float32)
    return out

def _pin_mesh_z_min_to_zero(mesh: pv.PolyData) -> pv.PolyData:
    """Trasla la mesh lungo Z in modo che zmin=0, mantenendo invariati X e Y."""
    if mesh.n_points < 1:
        return mesh
    points = np.asarray(mesh.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        return mesh
    z_min = float(np.min(points[:, 2]))
    shifted = points.copy()
    shifted[:, 2] -= z_min
    out = mesh.copy(deep=True)
    out.points = shifted.astype(np.float32)
    return out

def _rotate_mesh_x_deg(mesh: pv.PolyData, angle_deg: float) -> pv.PolyData:
    """Ruota la mesh attorno all'asse X rispetto al suo centro geometrico."""
    if mesh.n_points < 1:
        return mesh
    angle = float(angle_deg)
    if not np.isfinite(angle) or abs(angle) < 1e-12:
        return mesh
    points = np.asarray(mesh.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        return mesh
    center = points.mean(axis=0)
    centered = points - center
    t = np.deg2rad(angle)
    c = float(np.cos(t))
    s = float(np.sin(t))
    r = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    rotated = centered @ r.T + center
    out = mesh.copy(deep=True)
    out.points = rotated.astype(np.float32)
    return out

def _pin_start_extremity_y_to_zero(mesh: pv.PolyData, x_slice_ratio: float = 0.02) -> pv.PolyData:
    """
    Trasla la mesh lungo Y in modo che l'estremita' iniziale (lato x minimo) abbia y=0.
    L'estremita' viene stimata con i punti nel primo tratto lungo X.
    """
    if mesh.n_points < 1:
        return mesh
    points = np.asarray(mesh.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        return mesh
    x = points[:, 0]
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    dx = x_max - x_min
    ratio = min(max(float(x_slice_ratio), 1e-4), 0.25)
    x_thr = x_min + dx * ratio
    mask = x <= x_thr
    if not np.any(mask):
        mask = x == x_min
    y_ref = float(np.median(points[mask, 1]))
    shifted = points.copy()
    shifted[:, 1] -= y_ref
    out = mesh.copy(deep=True)
    out.points = shifted.astype(np.float32)
    return out


def _open_mesh_final_extremity_x(mesh: pv.PolyData, cut_mm: float) -> pv.PolyData:
    """
    Apre l'estremita' finale (lato x massimo) rimuovendo una coda di spessore cut_mm.
    Questo crea un bordo aperto stabile anche quando marching/smoothing tendono a richiudere.
    """
    if mesh.n_points < 3:
        return mesh
    cut = float(cut_mm)
    if not np.isfinite(cut) or cut <= 0.0:
        return mesh

    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    if (xmax - xmin) <= 1e-6:
        return mesh

    x_keep_max = float(xmax - cut)
    if x_keep_max <= xmin + 1e-6:
        logging.warning(
            "stl_open_final_mm troppo grande (%.3f): salto apertura estremita' finale.", cut
        )
        return mesh

    clipped = mesh.clip_box(
        bounds=(xmin, x_keep_max, ymin, ymax, zmin, zmax),
        invert=False,
    )
    if clipped.n_points == 0:
        logging.warning("Apertura estremita' finale non applicata: clip ha prodotto mesh vuota.")
        return mesh
    return clipped.extract_surface().triangulate()


def _resolve_texture_path(path_value: str | None, root_dir: Path) -> Path | None:
    if not path_value:
        return None
    p = Path(path_value)
    if not p.is_absolute():
        p = root_dir / p
    return p


def _parse_hex_color(color_value: str | None, fallback_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[float, float, float]:
    if not color_value:
        return fallback_rgb
    raw = str(color_value).strip()
    if raw.startswith("#"):
        raw = raw[1:]
    if len(raw) != 6:
        logging.warning(f"Colore esadecimale non valido '{color_value}', uso fallback.")
        return fallback_rgb
    try:
        r = int(raw[0:2], 16) / 255.0
        g = int(raw[2:4], 16) / 255.0
        b = int(raw[4:6], 16) / 255.0
        return (float(r), float(g), float(b))
    except ValueError:
        logging.warning(f"Colore esadecimale non valido '{color_value}', uso fallback.")
        return fallback_rgb


def _compute_planar_uv(points: np.ndarray, uv_plane: str) -> np.ndarray:
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if uv_plane == "xy":
        a = points[:, 0]
        b = points[:, 1]
    elif uv_plane == "yz":
        a = points[:, 1]
        b = points[:, 2]
    else:  # default "xz"
        a = points[:, 0]
        b = points[:, 2]

    a_min, a_max = float(np.min(a)), float(np.max(a))
    b_min, b_max = float(np.min(b)), float(np.max(b))
    da = max(a_max - a_min, 1e-9)
    db = max(b_max - b_min, 1e-9)
    u = (a - a_min) / da
    v = (b - b_min) / db
    return np.column_stack([u, v]).astype(np.float32)


def _write_textured_obj(
    mesh: pv.PolyData,
    obj_path: Path,
    color_tex_path: Path | None = None,
    base_color_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_tex_path: Path | None = None,
    roughness_tex_path: Path | None = None,
    uv_plane: str = "xz",
):
    mesh_tri = mesh.extract_surface().triangulate()
    points = np.asarray(mesh_tri.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("Mesh troppo piccola per export texturizzato.")

    faces = np.asarray(mesh_tri.faces, dtype=np.int64)
    if faces.size == 0:
        raise ValueError("Mesh senza facce triangolari per export texturizzato.")
    faces = faces.reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise ValueError("Sono supportate solo facce triangolari.")
    tri = faces[:, 1:]
    uv = _compute_planar_uv(points, uv_plane=uv_plane)

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix(".mtl")

    color_dst = None
    if color_tex_path is not None:
        color_dst = obj_path.parent / color_tex_path.name
        if color_tex_path.resolve() != color_dst.resolve():
            shutil.copy2(color_tex_path, color_dst)
    normal_dst = None
    roughness_dst = None
    if normal_tex_path:
        normal_dst = obj_path.parent / normal_tex_path.name
        if normal_tex_path.resolve() != normal_dst.resolve():
            shutil.copy2(normal_tex_path, normal_dst)
    if roughness_tex_path:
        roughness_dst = obj_path.parent / roughness_tex_path.name
        if roughness_tex_path.resolve() != roughness_dst.resolve():
            shutil.copy2(roughness_tex_path, roughness_dst)

    with open(mtl_path, "w", encoding="utf-8") as mtl_f:
        mtl_f.write("newmtl vessel_material\n")
        mtl_f.write("Ka 1.0000 1.0000 1.0000\n")
        mtl_f.write(f"Kd {base_color_rgb[0]:.4f} {base_color_rgb[1]:.4f} {base_color_rgb[2]:.4f}\n")
        mtl_f.write("Ks 0.0500 0.0500 0.0500\n")
        mtl_f.write("Ns 64.0000\n")
        mtl_f.write("illum 2\n")
        if color_dst is not None:
            mtl_f.write(f"map_Kd {color_dst.name}\n")
        if normal_dst is not None:
            # Alcuni viewer usano map_Bump, altri bump.
            mtl_f.write(f"map_Bump {normal_dst.name}\n")
            mtl_f.write(f"bump {normal_dst.name}\n")
        if roughness_dst is not None:
            # Estensione PBR supportata da diversi viewer OBJ moderni.
            mtl_f.write(f"map_Pr {roughness_dst.name}\n")

    with open(obj_path, "w", encoding="utf-8") as obj_f:
        obj_f.write(f"mtllib {mtl_path.name}\n")
        obj_f.write("o vessel_mesh\n")
        for x, y, z in points:
            obj_f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uv:
            obj_f.write(f"vt {u:.6f} {v:.6f}\n")
        obj_f.write("usemtl vessel_material\n")
        for i0, i1, i2 in tri:
            # OBJ e' 1-based; riuso indice vertice per vt.
            a = int(i0) + 1
            b = int(i1) + 1
            c = int(i2) + 1
            obj_f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")


def _write_textured_glb(
    mesh: pv.PolyData,
    glb_path: Path,
    color_tex_path: Path | None = None,
    base_color_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_tex_path: Path | None = None,
    roughness_tex_path: Path | None = None,
    uv_plane: str = "xz",
    unit_scale: float = 1.0,
    blender_axis_fix: bool = False,
):
    try:
        import importlib
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Export GLB richiede 'trimesh' e 'Pillow'. "
            "Installa con: pip install trimesh Pillow"
        ) from exc
    trimesh = importlib.import_module("trimesh")

    mesh_tri = mesh.extract_surface().triangulate()
    points = np.asarray(mesh_tri.points, dtype=np.float64)
    if points.shape[0] < 3:
        raise ValueError("Mesh troppo piccola per export GLB.")

    faces = np.asarray(mesh_tri.faces, dtype=np.int64)
    if faces.size == 0:
        raise ValueError("Mesh senza facce triangolari per export GLB.")
    faces = faces.reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise ValueError("Sono supportate solo facce triangolari per export GLB.")
    tri = faces[:, 1:]

    scale = float(unit_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"unit_scale non valido per export GLB: {unit_scale}")
    if abs(scale - 1.0) > 1e-12:
        points = points * scale

    # glTF e' Y-up; Blender internamente e' Z-up e applica conversione in import.
    # Questa pre-rotazione (+90° su X) compensa il comportamento del loader Blender
    # così il GLB appare orientato come lo STL importato nello stesso scene setup.
    if blender_axis_fix:
        t = np.deg2rad(90.0)
        c = float(np.cos(t))
        s = float(np.sin(t))
        r = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
        points = points @ r.T

    uv = _compute_planar_uv(points, uv_plane=uv_plane)

    base_color_tex = None
    if color_tex_path is not None:
        base_color_tex = Image.open(color_tex_path).convert("RGB")
    normal_tex = None
    roughness_tex = None
    if normal_tex_path is not None:
        normal_tex = Image.open(normal_tex_path).convert("RGB")
    if roughness_tex_path is not None:
        roughness_tex = Image.open(roughness_tex_path).convert("L")

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=base_color_tex,
        baseColorFactor=[base_color_rgb[0], base_color_rgb[1], base_color_rgb[2], 1.0],
        normalTexture=normal_tex,
        metallicFactor=0.0,
        roughnessFactor=1.0 if roughness_tex is not None else 0.6,
        metallicRoughnessTexture=roughness_tex,
    )
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    tri_mesh = trimesh.Trimesh(vertices=points, faces=tri, visual=visual, process=False)

    glb_path.parent.mkdir(parents=True, exist_ok=True)
    glb_bytes = trimesh.exchange.gltf.export_glb(tri_mesh)
    with open(glb_path, "wb") as glb_f:
        glb_f.write(glb_bytes)

def _pick_angle_columns(df: pd.DataFrame):
    pitch_col = "Pitch_corr_deg" if "Pitch_corr_deg" in df.columns else "Pitch_deg"
    roll_col = "Roll_corr_deg" if "Roll_corr_deg" in df.columns else "Roll_deg"
    yaw_col = "Yaw_corr_deg" if "Yaw_corr_deg" in df.columns else "Yaw_deg"
    missing = [c for c in [pitch_col, roll_col, yaw_col] if c not in df.columns]
    if missing: raise KeyError(f"Colonne angolari mancanti: {missing}")
    return pitch_col, roll_col, yaw_col

def _validate_columns(df: pd.DataFrame):
    required = ["Pos_X_mm", "Pos_Y_mm", "Pos_Z_mm"]
    missing = [c for c in required if c not in df.columns]
    if missing: raise KeyError(f"Colonne posizione mancanti: {missing}")

# ---------------------------------------------------------
# FUNZIONE PRINCIPALE DELLA PIPELINE
# ---------------------------------------------------------
def render_3d(aligned_csv: Path, frames_dir: Path, output_image: Path, config: dict):
    """
    Legge i dati allineati e i frame segmentati per generare un render 3D della scansione.
    """
    logging.info("Avvio modulo di rendering 3D...")
    
    # Estrazione parametri di configurazione
    cfg = config.get("visualization", {})
    window_angle = _normalize_window_size(cfg.get("window_angle", 31))
    window_pos = _normalize_window_size(cfg.get("window_pos", 21))
    ema_alpha_angle = cfg.get("ema_alpha_angle", 0.35)
    ema_alpha_pos = cfg.get("ema_alpha_pos", 0.45)
    step_frame = cfg.get("step_frame", 2)
    max_angle_step = cfg.get("max_angle_step_deg", 4.0)
    
    # Parametri Roll
    no_roll = cfg.get("no_roll", False)
    roll_gain = cfg.get("roll_gain", 0.45)
    roll_max_abs = cfg.get("roll_max_abs_deg", 18.0)
    roll_baseline_frames = cfg.get("roll_baseline_frames", 20)
    
    # Parametri Visivi
    mm_per_pixel_x = cfg.get("mm_per_pixel_x", 0.10)
    mm_per_pixel_z = cfg.get("mm_per_pixel_z", 0.10)
    frame_size_gain = cfg.get("frame_size_gain", 1.0)
    mesh_opacity = cfg.get("mesh_opacity", 0.85)
    trim_edges = max(0, int(cfg.get("trim_edges", 8)))
    open_tail_slices = max(0, int(cfg.get("open_tail_slices", 0)))
    frame_glob = cfg.get("frame_glob", "*_pred_mask.png")
    off_screen = cfg.get("off_screen_rendering", True) # Default True per pipeline
    components_to_keep = max(1, int(cfg.get("components_to_keep", 2)))
    min_component_voxels = max(0, int(cfg.get("min_component_voxels", 0)))
    stl_smoothing_enabled = bool(cfg.get("stl_smoothing_enabled", True))
    stl_smoothing_iterations = max(1, int(cfg.get("stl_smoothing_iterations", 30)))
    stl_smoothing_relaxation = float(cfg.get("stl_smoothing_relaxation_factor", 0.01))
    stl_smoothing_relaxation = min(max(stl_smoothing_relaxation, 1e-4), 0.5)
    stl_smoothing_boundary = bool(cfg.get("stl_smoothing_boundary_smoothing", True))
    stl_smoothing_feature = bool(cfg.get("stl_smoothing_feature_smoothing", False))
    stl_smoothing_edge_angle = float(cfg.get("stl_smoothing_edge_angle", 15.0))
    stl_smoothing_feature_angle = float(cfg.get("stl_smoothing_feature_angle", 45.0))
    stl_smoothing_method = str(cfg.get("stl_smoothing_method", "laplacian")).strip().lower()
    if stl_smoothing_method not in {"laplacian", "taubin"}:
        logging.warning(f"Metodo smoothing STL non valido '{stl_smoothing_method}', uso 'laplacian'.")
        stl_smoothing_method = "laplacian"
    stl_smoothing_taubin_pass_band = float(cfg.get("stl_smoothing_taubin_pass_band", 0.10))
    stl_smoothing_taubin_pass_band = min(max(stl_smoothing_taubin_pass_band, 1e-4), 2.0)
    stl_align_longest_axis_to_x = bool(cfg.get("stl_align_longest_axis_to_x", True))
    stl_rotate_x_deg = float(cfg.get("stl_rotate_x_deg", 0.0))
    stl_pin_start_extremity_y_to_zero = bool(cfg.get("stl_pin_start_extremity_y_to_zero", True))
    stl_extremity_slice_ratio = float(cfg.get("stl_extremity_slice_ratio", 0.02))
    stl_open_final_mm = max(0.0, float(cfg.get("stl_open_final_mm", 0.0)))
    stl_pin_z_min_to_zero = bool(cfg.get("stl_pin_z_min_to_zero", True))
    stl_pin_yz_min_to_zero = bool(cfg.get("stl_pin_yz_min_to_zero", True))
    textured_export_enabled = bool(cfg.get("textured_export_enabled", False))
    textured_export_format = str(cfg.get("textured_export_format", "obj")).strip().lower()
    if textured_export_format not in {"obj", "glb"}:
        logging.warning(f"Formato textured export non valido '{textured_export_format}', uso 'obj'.")
        textured_export_format = "obj"
    texture_uv_plane = str(cfg.get("texture_uv_plane", "xz")).strip().lower()
    if texture_uv_plane not in {"xy", "xz", "yz"}:
        logging.warning(f"texture_uv_plane non valido '{texture_uv_plane}', uso 'xz'.")
        texture_uv_plane = "xz"
    texture_color_hex = str(cfg.get("texture_color_hex", "#ffffff")).strip()
    base_color_rgb = _parse_hex_color(texture_color_hex, fallback_rgb=(1.0, 1.0, 1.0))
    texture_color_path = _resolve_texture_path(cfg.get("texture_color_path", None), Path(__file__).resolve().parent.parent)
    texture_normal_path = _resolve_texture_path(cfg.get("texture_normal_path", None), Path(__file__).resolve().parent.parent)
    texture_roughness_path = _resolve_texture_path(cfg.get("texture_roughness_path", None), Path(__file__).resolve().parent.parent)
    textured_glb_unit_scale = float(cfg.get("textured_glb_unit_scale", 0.001))
    textured_glb_blender_axis_fix = bool(cfg.get("textured_glb_blender_axis_fix", True))
    if not np.isfinite(textured_glb_unit_scale) or textured_glb_unit_scale <= 0.0:
        logging.warning(
            f"textured_glb_unit_scale non valido '{textured_glb_unit_scale}', uso 0.001."
        )
        textured_glb_unit_scale = 0.001
    volume_smoothing_enabled = bool(cfg.get("volume_smoothing_enabled", False))
    volume_smoothing_sigma_frames = max(0.0, float(cfg.get("volume_smoothing_sigma_frames", 1.0)))
    volume_smoothing_sigma_y = max(0.0, float(cfg.get("volume_smoothing_sigma_y", 0.8)))
    volume_smoothing_sigma_x = max(0.0, float(cfg.get("volume_smoothing_sigma_x", 0.8)))
    surface_field = str(cfg.get("surface_field", "binary")).strip().lower()
    if surface_field not in {"binary", "sdf"}:
        logging.warning(f"Surface field non valido '{surface_field}', uso 'binary'.")
        surface_field = "binary"
    odometry_warp_enabled = bool(cfg.get("odometry_warp_enabled", True))
    odometry_warp_voxel_size_mm = float(cfg.get("odometry_warp_voxel_size_mm", 0.25))
    odometry_warp_max_grid_dim = int(cfg.get("odometry_warp_max_grid_dim", 384))
    odometry_warp_close_iterations = int(cfg.get("odometry_warp_close_iterations", 1))
    odometry_spacing_max_ratio = float(cfg.get("odometry_spacing_max_ratio", 2.5))
    sdf_smoothing_sigma_frames = max(0.0, float(cfg.get("sdf_smoothing_sigma_frames", 1.4)))
    sdf_smoothing_sigma_y = max(0.0, float(cfg.get("sdf_smoothing_sigma_y", 1.0)))
    sdf_smoothing_sigma_x = max(0.0, float(cfg.get("sdf_smoothing_sigma_x", 1.0)))
    contour_method = str(cfg.get("contour_method", "flying_edges")).strip().lower()
    if contour_method not in {"contour", "marching_cubes", "flying_edges"}:
        logging.warning(f"Metodo contour non valido '{contour_method}', uso 'flying_edges'.")
        contour_method = "flying_edges"
    iso_value = float(cfg.get("iso_value", 0.5))
    iso_value = min(max(iso_value, 0.05), 0.95)

    # 1. Caricamento CSV
    df = pd.read_csv(aligned_csv)
    _validate_columns(df)
    pitch_col, roll_col, yaw_col = _pick_angle_columns(df)

    pitch_deg = _limit_step(_smooth_angle_deg(df[pitch_col].to_numpy(float), window_angle, ema_alpha_angle), max_angle_step)
    roll_deg = _limit_step(_smooth_angle_deg(df[roll_col].to_numpy(float), window_angle, ema_alpha_angle), max_angle_step)
    yaw_deg = _limit_step(_smooth_angle_deg(df[yaw_col].to_numpy(float), window_angle, ema_alpha_angle), max_angle_step)

    if no_roll:
        roll_deg[:] = 0.0
    else:
        roll_deg = _stabilize_roll_deg(roll_deg, roll_gain, roll_max_abs, roll_baseline_frames)

    pos_x = _smooth_linear(df["Pos_X_mm"].to_numpy(float), window_pos, ema_alpha_pos)
    pos_y = _smooth_linear(df["Pos_Y_mm"].to_numpy(float), window_pos, ema_alpha_pos)
    pos_z = _smooth_linear(df["Pos_Z_mm"].to_numpy(float), window_pos, ema_alpha_pos)

    logging.info(f"Diagnostica Render: range Pos_X={pos_x.max()-pos_x.min():.2f}mm, Pos_Y={pos_y.max()-pos_y.min():.2f}mm")

    # 2. Caricamento Frame
    frame_paths = sorted(frames_dir.glob(frame_glob))
    if not frame_paths:
        raise FileNotFoundError(f"Nessun frame trovato in {frames_dir} con pattern '{frame_glob}'.")

    # 3. Costruzione volume 3D e marching cubes

    total_frames = min(len(df), len(frame_paths))
    sampled_indices = []
    masks_2d = []

    for frame_idx in range(total_frames):
        in_stable_interval = trim_edges <= frame_idx < (total_frames - trim_edges)
        if frame_idx % max(1, step_frame) != 0 or not in_stable_interval:
            continue

        frame = cv2.imread(str(frame_paths[frame_idx]), cv2.IMREAD_UNCHANGED)
        if frame is None:
            continue

        # Gestione robusta:
        # - maschere raw multi-classe (0/1/2): foreground = classe != 2
        # - maschere raw binarie (0/1): foreground = classe 0 (blu), classe 1 = "resto"
        # - maschere vis RGB con grigio: foreground = pixel != grigio
        # - maschere vis RGB binarie blu/rosso: foreground = pixel blu
        if frame.ndim == 2:
            unique_vals = np.unique(frame)
            if np.all(np.isin(unique_vals, [0, 1])):
                fg_class = int(cfg.get("binary_foreground_class", 0))
                mask_bin = frame == fg_class
            else:
                bg_class = int(cfg.get("background_class_value", 2))
                mask_bin = frame != bg_class
        else:
            if frame.shape[2] == 4:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            else:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bg_rgb = np.array(cfg.get("background_rgb", [160, 160, 160]), dtype=np.uint8)
            bg_present = np.any(np.all(frame_rgb == bg_rgb, axis=2))
            if bg_present:
                mask_bin = np.any(frame_rgb != bg_rgb, axis=2)
            else:
                fg_rgb = np.array(cfg.get("binary_foreground_rgb", [0, 0, 255]), dtype=np.uint8)
                mask_bin = np.all(frame_rgb == fg_rgb, axis=2)

        if np.any(mask_bin):
            sampled_indices.append(frame_idx)
            masks_2d.append(mask_bin.astype(np.uint8))

    if not masks_2d:
        raise ValueError("Nessun voxel foreground trovato nelle maschere per generare il volume 3D.")

    volume = np.stack(masks_2d, axis=0)  # (n_frames, h, w)
    grid_spacing_xyz = None
    grid_origin_xyz = (0.0, 0.0, 0.0)

    if odometry_warp_enabled:
        try:
            volume, grid_spacing_xyz, grid_origin_xyz = _build_warped_volume_from_odometry(
                masks_2d=masks_2d,
                sampled_indices=sampled_indices,
                pos_x=pos_x,
                pos_y=pos_y,
                pos_z=pos_z,
                pitch_deg=pitch_deg,
                yaw_deg=yaw_deg,
                roll_deg=roll_deg,
                mm_per_pixel_x=mm_per_pixel_x,
                mm_per_pixel_z=mm_per_pixel_z,
                frame_size_gain=frame_size_gain,
                voxel_size_mm=odometry_warp_voxel_size_mm,
                max_grid_dim=odometry_warp_max_grid_dim,
                close_iterations=odometry_warp_close_iterations,
            )
            logging.info(
                "Warping odometrico attivo: "
                f"shape={volume.shape}, voxel={grid_spacing_xyz[0]:.4f}mm."
            )
        except Exception as exc:
            logging.warning(f"Warping odometrico fallito, fallback a stack assiale: {exc}")
            grid_spacing_xyz = None

    # Rimozione rumore 3D: mantiene le N componenti piu' grandi (non solo una),
    # con eventuale soglia minima in voxel.
    labels, n_labels = ndi.label(volume > 0)
    if n_labels > 0:
        counts = np.bincount(labels.ravel())
        counts[0] = 0  # ignora sfondo
        label_ids = np.arange(len(counts))
        valid = label_ids[(label_ids != 0) & (counts >= min_component_voxels)]
        if valid.size > 0:
            valid_sorted = valid[np.argsort(counts[valid])[::-1]]
            keep_labels = valid_sorted[:components_to_keep]
            keep_mask = np.isin(labels, keep_labels)
            volume = keep_mask.astype(np.uint8)

    # Opzionale: forza l'apertura dell'estremita' finale azzerando le ultime N slice.
    if open_tail_slices > 0:
        tail_n = min(open_tail_slices, volume.shape[0])
        if tail_n > 0:
            volume[-tail_n:, :, :] = 0
            logging.info(f"Apertura estremita' finale: azzerate le ultime {tail_n} slice del volume.")
    if surface_field == "sdf":
        fg = volume > 0
        dist_out = ndi.distance_transform_edt(~fg)
        dist_in = ndi.distance_transform_edt(fg)
        # Signed distance: negativo dentro la struttura, positivo fuori.
        volume_scalar = (dist_out - dist_in).astype(np.float32)
        if sdf_smoothing_sigma_frames > 0 or sdf_smoothing_sigma_y > 0 or sdf_smoothing_sigma_x > 0:
            volume_scalar = ndi.gaussian_filter(
                volume_scalar,
                sigma=(sdf_smoothing_sigma_frames, sdf_smoothing_sigma_y, sdf_smoothing_sigma_x),
                mode="nearest",
            )
        if iso_value > 0:
            logging.info("iso_value ignorato con surface_field='sdf' (isovalue fisso a 0.0).")
        iso_surface_value = 0.0
        logging.info(
            "Campo SDF per contour attivo: "
            f"sigma_frames={sdf_smoothing_sigma_frames:.2f}, "
            f"sigma_y={sdf_smoothing_sigma_y:.2f}, "
            f"sigma_x={sdf_smoothing_sigma_x:.2f}."
        )
    else:
        volume_scalar = volume.astype(np.float32)
        if volume_smoothing_enabled and (volume_smoothing_sigma_frames > 0 or volume_smoothing_sigma_y > 0 or volume_smoothing_sigma_x > 0):
            volume_scalar = ndi.gaussian_filter(
                volume_scalar,
                sigma=(volume_smoothing_sigma_frames, volume_smoothing_sigma_y, volume_smoothing_sigma_x),
                mode="nearest",
            )
            volume_scalar = np.clip(volume_scalar, 0.0, 1.0)
            logging.info(
                "Smoothing volume 3D applicato: "
                f"sigma_frames={volume_smoothing_sigma_frames:.2f}, "
                f"sigma_y={volume_smoothing_sigma_y:.2f}, "
                f"sigma_x={volume_smoothing_sigma_x:.2f}."
            )
        iso_surface_value = iso_value

    n_frames, h_px, w_px = volume_scalar.shape

    # Stima spacing lungo avanzamento sonda da traiettoria odometrica (legacy stack assiale).
    if grid_spacing_xyz is None:
        if len(sampled_indices) > 1:
            dx = np.diff(pos_x[sampled_indices])
            dy = np.diff(pos_y[sampled_indices])
            dz = np.diff(pos_z[sampled_indices])
            step_mm = float(np.median(np.sqrt(dx * dx + dy * dy + dz * dz)))
            if not np.isfinite(step_mm) or step_mm <= 0:
                step_mm = mm_per_pixel_z
        else:
            step_mm = mm_per_pixel_z

        inplane_mm = max(1e-6, float(min(mm_per_pixel_x, mm_per_pixel_z) * frame_size_gain))
        max_step = inplane_mm * max(1.0, odometry_spacing_max_ratio)
        if step_mm > max_step:
            logging.info(
                f"step_mm clamped da {step_mm:.4f} a {max_step:.4f} "
                f"(ratio max {odometry_spacing_max_ratio:.2f}x in-plane)."
            )
            step_mm = max_step
        grid_spacing_xyz = (
            float(mm_per_pixel_x * frame_size_gain),
            float(mm_per_pixel_z * frame_size_gain),
            float(step_mm),
        )

    spacing = (grid_spacing_xyz[2], grid_spacing_xyz[1], grid_spacing_xyz[0])
    grid = pv.ImageData(
        dimensions=(w_px, h_px, n_frames),
        spacing=(spacing[2], spacing[1], spacing[0]),
        origin=grid_origin_xyz,
    )
    grid.point_data["values"] = volume_scalar.transpose(2, 1, 0).flatten(order="F")

    # VTK contour usa marching cubes per estrarre l'isovalue 0.5.
    mesh = grid.contour(isosurfaces=[iso_surface_value], scalars="values", method=contour_method)
    if mesh.n_points == 0:
        raise ValueError("Marching cubes non ha prodotto una superficie valida.")

    output_image.parent.mkdir(parents=True, exist_ok=True)

    # Se l'output richiesto è STL, esporta direttamente la mesh.
    if output_image.suffix.lower() == ".stl":
        mesh_to_save = mesh
        if stl_align_longest_axis_to_x:
            mesh_to_save = _align_mesh_longest_axis_to_x(mesh_to_save)
            bounds = mesh_to_save.bounds
            dx = float(bounds[1] - bounds[0])
            dy = float(bounds[3] - bounds[2])
            dz = float(bounds[5] - bounds[4])
            logging.info(
                "Orientamento STL: asse principale allineato a X "
                f"(extents mm approx: X={dx:.2f}, Y={dy:.2f}, Z={dz:.2f})."
            )
        if stl_smoothing_enabled:
            pre_smooth_mesh = mesh_to_save
            try:
                if stl_smoothing_method == "taubin":
                    mesh_to_save = mesh_to_save.smooth_taubin(
                        n_iter=stl_smoothing_iterations,
                        pass_band=stl_smoothing_taubin_pass_band,
                        edge_angle=stl_smoothing_edge_angle,
                        feature_angle=stl_smoothing_feature_angle,
                        boundary_smoothing=stl_smoothing_boundary,
                        feature_smoothing=stl_smoothing_feature,
                    )
                    logging.info(
                        "Smoothing STL Taubin applicato: "
                        f"n_iter={stl_smoothing_iterations}, "
                        f"pass_band={stl_smoothing_taubin_pass_band:.4f}, "
                        f"boundary={stl_smoothing_boundary}, "
                        f"feature={stl_smoothing_feature}."
                    )
                else:
                    mesh_to_save = mesh_to_save.smooth(
                        n_iter=stl_smoothing_iterations,
                        relaxation_factor=stl_smoothing_relaxation,
                        edge_angle=stl_smoothing_edge_angle,
                        feature_angle=stl_smoothing_feature_angle,
                        boundary_smoothing=stl_smoothing_boundary,
                        feature_smoothing=stl_smoothing_feature,
                    )
                    logging.info(
                        "Smoothing STL Laplacian applicato: "
                        f"n_iter={stl_smoothing_iterations}, "
                        f"relax={stl_smoothing_relaxation:.4f}, "
                        f"boundary={stl_smoothing_boundary}, "
                        f"feature={stl_smoothing_feature}."
                    )
            except Exception as exc:
                logging.warning(f"Smoothing STL fallito, salvo mesh originale: {exc}")
                mesh_to_save = pre_smooth_mesh

        if abs(stl_rotate_x_deg) > 1e-12:
            mesh_to_save = _rotate_mesh_x_deg(mesh_to_save, stl_rotate_x_deg)
            logging.info(f"Rotazione STL applicata attorno a X: {stl_rotate_x_deg:.2f} deg.")

        if stl_pin_start_extremity_y_to_zero:
            mesh_to_save = _pin_start_extremity_y_to_zero(mesh_to_save, x_slice_ratio=stl_extremity_slice_ratio)
            b = mesh_to_save.bounds
            logging.info(
                "Posizionamento STL applicato: estremita' iniziale a y=0 "
                f"(xmin={b[0]:.2f}, xmax={b[1]:.2f})."
            )

        if stl_pin_z_min_to_zero:
            mesh_to_save = _pin_mesh_z_min_to_zero(mesh_to_save)
            b = mesh_to_save.bounds
            logging.info(
                "Posizionamento STL applicato: zmin=0 "
                f"(zmax={b[5]:.2f})."
            )

        if stl_pin_yz_min_to_zero:
            mesh_to_save = _pin_mesh_yz_min_to_zero(mesh_to_save)
            b = mesh_to_save.bounds
            logging.info(
                "Posizionamento STL applicato: ymin=0, zmin=0 "
                f"(xmin={b[0]:.2f}, xmax={b[1]:.2f})."
            )

        if stl_open_final_mm > 0.0:
            mesh_to_save = _open_mesh_final_extremity_x(mesh_to_save, stl_open_final_mm)
            b = mesh_to_save.bounds
            logging.info(
                "Apertura estremita' finale STL applicata: "
                f"cut={stl_open_final_mm:.2f}mm (xmax finale={b[1]:.2f})."
            )

        mesh_to_save.save(str(output_image))
        logging.info(f"Mesh 3D salvata in STL: {output_image}")
        if textured_export_enabled:
            if texture_color_path is not None and not texture_color_path.exists():
                logging.warning(f"texture_color_path non trovato: {texture_color_path}. Uso solo texture_color_hex.")
                texture_color_path = None
            if texture_normal_path is not None and not texture_normal_path.exists():
                logging.warning(f"texture_normal_path non trovato: {texture_normal_path}. Ignoro normal map.")
                texture_normal_path = None
            if texture_roughness_path is not None and not texture_roughness_path.exists():
                logging.warning(f"texture_roughness_path non trovato: {texture_roughness_path}. Ignoro roughness map.")
                texture_roughness_path = None
            textured_out = output_image.with_name(f"{output_image.stem}_textured.{textured_export_format}")
            try:
                if textured_export_format == "glb":
                    _write_textured_glb(
                        mesh=mesh_to_save,
                        glb_path=textured_out,
                        color_tex_path=texture_color_path,
                        base_color_rgb=base_color_rgb,
                        normal_tex_path=texture_normal_path,
                        roughness_tex_path=texture_roughness_path,
                        uv_plane=texture_uv_plane,
                        unit_scale=textured_glb_unit_scale,
                        blender_axis_fix=textured_glb_blender_axis_fix,
                    )
                else:
                    _write_textured_obj(
                        mesh=mesh_to_save,
                        obj_path=textured_out,
                        color_tex_path=texture_color_path,
                        base_color_rgb=base_color_rgb,
                        normal_tex_path=texture_normal_path,
                        roughness_tex_path=texture_roughness_path,
                        uv_plane=texture_uv_plane,
                    )
                logging.info(f"Mesh texturizzata salvata: {textured_out}")
            except Exception as exc:
                logging.warning(f"Export texturizzato fallito: {exc}")
        return output_image

    # Fallback: rendering immagine per output non STL (es. PNG).
    plotter = pv.Plotter(title="Scansione Rene Segmentata", off_screen=off_screen)
    plotter.add_axes()
    plotter.add_mesh(mesh, color="#0066FF", opacity=mesh_opacity, smooth_shading=True, show_edges=False)
    plotter.set_background("white")
    if off_screen:
        plotter.screenshot(str(output_image), transparent_background=True)
        logging.info(f"Render 3D (marching cubes) salvato in background: {output_image}")
    else:
        logging.info("Apertura finestra 3D interattiva. Chiudere la finestra per continuare la pipeline.")
        plotter.show(screenshot=str(output_image))
        logging.info(f"Render 3D (marching cubes) salvato: {output_image}")
        
    return output_image
