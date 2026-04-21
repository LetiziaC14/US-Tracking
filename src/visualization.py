import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyvista as pv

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
    frame_glob = cfg.get("frame_glob", "*_pred_mask.png")
    off_screen = cfg.get("off_screen_rendering", True) # Default True per pipeline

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

    # 3. Costruzione Scena 3D
    # Se off_screen è True, PyVista renderizza in background senza aprire GUI
    plotter = pv.Plotter(title="Scansione Rene Segmentata", off_screen=off_screen)
    plotter.add_axes()

    total_frames = min(len(df), len(frame_paths))
    
    for frame_idx in range(total_frames):
        in_stable_interval = trim_edges <= frame_idx < (total_frames - trim_edges)

        if frame_idx % max(1, step_frame) == 0 and in_stable_interval:
            frame = cv2.imread(str(frame_paths[frame_idx]), cv2.IMREAD_UNCHANGED)
            if frame is None:
                continue

            if frame.ndim == 2: frame_rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 4: frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            else: frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            h_px, w_px, _ = frame_rgb.shape
            width_mm = w_px * mm_per_pixel_x * frame_size_gain
            height_mm = h_px * mm_per_pixel_z * frame_size_gain

            tex = pv.Texture(frame_rgb)
            plane = pv.Plane(
                center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0),
                i_size=width_mm, j_size=height_mm,
                i_resolution=1, j_resolution=1
            )

            plane.rotate_x(float(pitch_deg[frame_idx]), point=(0.0, 0.0, 0.0), inplace=True)
            plane.rotate_y(float(roll_deg[frame_idx]), point=(0.0, 0.0, 0.0), inplace=True)
            plane.rotate_z(float(yaw_deg[frame_idx]), point=(0.0, 0.0, 0.0), inplace=True)
            plane.translate((float(pos_x[frame_idx]), float(pos_y[frame_idx]), float(pos_z[frame_idx])), inplace=True)

            plotter.add_mesh(plane, texture=tex, opacity=mesh_opacity, show_edges=False)

    # 4. Salvataggio
    plotter.set_background("white")
    output_image.parent.mkdir(parents=True, exist_ok=True)
    
    if off_screen:
        plotter.screenshot(str(output_image))
        logging.info(f"Render 3D salvato in background: {output_image}")
    else:
        logging.info("Apertura finestra 3D interattiva. Chiudere la finestra per continuare la pipeline.")
        plotter.show(screenshot=str(output_image))
        logging.info(f"Render 3D salvato: {output_image}")
        
    return output_image