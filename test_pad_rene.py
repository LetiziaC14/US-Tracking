import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyvista as pv

# =====================================================================
# --- CONFIGURAZIONE DEFAULT (SCANSIONE RENE) ---
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "data" / "01_raw" / "scansione_rene_2" / "scansione_eco.avi"
CSV_PATH = BASE_DIR / "data" / "03_outputs" / "scansione_rene_2" / "dati_video_odometria_allineati_rene.csv"

DEFAULT_WINDOW_ANGLE = 31
DEFAULT_WINDOW_POS = 21
DEFAULT_STEP_FRAME = 2
DEFAULT_MM_PER_PIXEL_X = 0.10
DEFAULT_MM_PER_PIXEL_Z = 0.10
DEFAULT_FRAME_SIZE_GAIN = 1.0
DEFAULT_MESH_OPACITY = 0.85
DEFAULT_MAX_ANGLE_STEP_DEG = 4.0
DEFAULT_EMA_ALPHA_ANGLE = 0.35
DEFAULT_EMA_ALPHA_POS = 0.45
DEFAULT_ROLL_GAIN = 0.45
DEFAULT_ROLL_MAX_ABS_DEG = 18.0
DEFAULT_ROLL_BASELINE_FRAMES = 20
DEFAULT_TRIM_EDGES = 8


def normalize_window_size(window_size: int) -> int:
    w = int(window_size)
    if w < 1:
        w = 1
    if w % 2 == 0:
        w += 1
    return w


def wrap_deg(values_deg: np.ndarray) -> np.ndarray:
    return ((values_deg + 180.0) % 360.0) - 180.0


def ema_filter(values: np.ndarray, alpha: float) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        return vals
    if alpha <= 0.0 or alpha >= 1.0:
        return vals
    out = np.empty_like(vals)
    out[0] = vals[0]
    for i in range(1, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return out


def smooth_linear(values: np.ndarray, window: int, ema_alpha: float = 0.0) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if window <= 1:
        return ema_filter(vals, ema_alpha)
    median = (
        pd.Series(vals)
        .rolling(window=window, center=True, min_periods=1)
        .median()
    )
    mean = (
        median
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    return ema_filter(mean, ema_alpha)


def smooth_angle_deg(values: np.ndarray, window: int, ema_alpha: float = 0.0) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if window <= 1:
        return wrap_deg(ema_filter(vals, ema_alpha))
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(vals)))
    median = (
        pd.Series(unwrapped)
        .rolling(window=window, center=True, min_periods=1)
        .median()
    )
    smoothed = (
        median
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    return wrap_deg(ema_filter(smoothed, ema_alpha))


def limit_step(values: np.ndarray, max_step_deg: float) -> np.ndarray:
    vals = np.asarray(values, dtype=float).copy()
    if max_step_deg <= 0 or len(vals) < 2:
        return vals
    for i in range(1, len(vals)):
        delta = vals[i] - vals[i - 1]
        if delta > max_step_deg:
            vals[i] = vals[i - 1] + max_step_deg
        elif delta < -max_step_deg:
            vals[i] = vals[i - 1] - max_step_deg
    return vals


def stabilize_roll_deg(
    roll_deg: np.ndarray,
    gain: float,
    max_abs_deg: float,
    baseline_frames: int,
) -> np.ndarray:
    vals = np.asarray(roll_deg, dtype=float).copy()
    if len(vals) == 0:
        return vals

    n0 = max(1, min(int(baseline_frames), len(vals)))
    baseline = float(np.nanmedian(vals[:n0]))
    vals = wrap_deg(vals - baseline)
    vals = vals * float(gain)

    if max_abs_deg > 0:
        vals = np.clip(vals, -float(max_abs_deg), float(max_abs_deg))
    return vals


def max_abs_delta(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(values))))


def pick_angle_columns(df: pd.DataFrame):
    pitch_col = "Pitch_corr_deg" if "Pitch_corr_deg" in df.columns else "Pitch_deg"
    roll_col = "Roll_corr_deg" if "Roll_corr_deg" in df.columns else "Roll_deg"
    yaw_col = "Yaw_corr_deg" if "Yaw_corr_deg" in df.columns else "Yaw_deg"

    missing = [c for c in [pitch_col, roll_col, yaw_col] if c not in df.columns]
    if missing:
        raise KeyError(f"Colonne angolari mancanti: {missing}")
    return pitch_col, roll_col, yaw_col


def validate_columns(df: pd.DataFrame):
    required = ["Pos_X_mm", "Pos_Y_mm", "Pos_Z_mm"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Colonne posizione mancanti: {missing}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ricostruzione 3D per scansione rene (frame ecografici + odometria)."
    )
    parser.add_argument("--window-angle", type=int, default=DEFAULT_WINDOW_ANGLE)
    parser.add_argument("--window-pos", type=int, default=DEFAULT_WINDOW_POS)
    parser.add_argument("--ema-alpha-angle", type=float, default=DEFAULT_EMA_ALPHA_ANGLE)
    parser.add_argument("--ema-alpha-pos", type=float, default=DEFAULT_EMA_ALPHA_POS)
    parser.add_argument("--step-frame", type=int, default=DEFAULT_STEP_FRAME)
    parser.add_argument("--mm-per-pixel-x", type=float, default=DEFAULT_MM_PER_PIXEL_X)
    parser.add_argument("--mm-per-pixel-z", type=float, default=DEFAULT_MM_PER_PIXEL_Z)
    parser.add_argument("--frame-size-gain", type=float, default=DEFAULT_FRAME_SIZE_GAIN)
    parser.add_argument("--mesh-opacity", type=float, default=DEFAULT_MESH_OPACITY)
    parser.add_argument("--max-angle-step", type=float, default=DEFAULT_MAX_ANGLE_STEP_DEG)
    parser.add_argument("--roll-gain", type=float, default=DEFAULT_ROLL_GAIN)
    parser.add_argument("--roll-max-abs", type=float, default=DEFAULT_ROLL_MAX_ABS_DEG)
    parser.add_argument("--roll-baseline-frames", type=int, default=DEFAULT_ROLL_BASELINE_FRAMES)
    parser.add_argument("--trim-edges", type=int, default=DEFAULT_TRIM_EDGES)
    parser.add_argument("--no-roll", action="store_true", help="Disattiva l'effetto roll.")
    parser.add_argument("--no-crop", action="store_true", help="Salta la ROI manuale e usa tutto il frame.")
    parser.add_argument(
        "--save-image",
        type=str,
        default="",
        help="Percorso PNG per salvare la visualizzazione finale (es: scansione_rene_3/render_finale.png).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    window_angle = normalize_window_size(args.window_angle)
    window_pos = normalize_window_size(args.window_pos)

    print("1) Caricamento CSV...")
    if not CSV_PATH.exists():
        print(f"Errore: CSV non trovato: {CSV_PATH}")
        sys.exit(1)
    df = pd.read_csv(CSV_PATH)
    validate_columns(df)
    pitch_col, roll_col, yaw_col = pick_angle_columns(df)

    print("   > Colonne usate:")
    print(f"     pitch={pitch_col}, roll={roll_col}, yaw={yaw_col}")
    print(
        f"   > window_angle={window_angle}, window_pos={window_pos}, "
        f"ema_angle={args.ema_alpha_angle:.2f}, ema_pos={args.ema_alpha_pos:.2f}, "
        f"STEP_FRAME={args.step_frame}"
    )

    pitch_deg = limit_step(
        smooth_angle_deg(df[pitch_col].to_numpy(dtype=float), window_angle, args.ema_alpha_angle),
        args.max_angle_step,
    )
    roll_deg = limit_step(
        smooth_angle_deg(df[roll_col].to_numpy(dtype=float), window_angle, args.ema_alpha_angle),
        args.max_angle_step,
    )
    yaw_deg = limit_step(
        smooth_angle_deg(df[yaw_col].to_numpy(dtype=float), window_angle, args.ema_alpha_angle),
        args.max_angle_step,
    )

    if args.no_roll:
        roll_deg[:] = 0.0
    else:
        roll_deg = stabilize_roll_deg(
            roll_deg,
            gain=args.roll_gain,
            max_abs_deg=args.roll_max_abs,
            baseline_frames=args.roll_baseline_frames,
        )

    pos_x = smooth_linear(df["Pos_X_mm"].to_numpy(dtype=float), window_pos, args.ema_alpha_pos)
    pos_y = smooth_linear(df["Pos_Y_mm"].to_numpy(dtype=float), window_pos, args.ema_alpha_pos)
    pos_z = smooth_linear(df["Pos_Z_mm"].to_numpy(dtype=float), window_pos, args.ema_alpha_pos)

    print("   > Diagnostica:")
    print(f"     max_delta pitch={max_abs_delta(pitch_deg):.2f}, roll={max_abs_delta(roll_deg):.2f}, yaw={max_abs_delta(yaw_deg):.2f}")
    print(f"     range roll={roll_deg.min():.2f}..{roll_deg.max():.2f} deg (gain={args.roll_gain:.2f}, clip=±{args.roll_max_abs:.1f})")
    print(f"     range Pos_X={pos_x.max()-pos_x.min():.2f} mm, Pos_Y={pos_y.max()-pos_y.min():.2f} mm, Pos_Z={pos_z.max()-pos_z.min():.2f} mm")

    print("2) Apertura video...")
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"Errore: video non apribile: {VIDEO_PATH}")
        sys.exit(1)

    ret, first_frame = cap.read()
    if not ret:
        print("Errore: impossibile leggere il primo frame del video.")
        sys.exit(1)

    if args.no_crop:
        x, y, w, h = 0, 0, first_frame.shape[1], first_frame.shape[0]
    else:
        print("\nSeleziona ROI con il mouse (INVIO/SPAZIO per confermare, 'c' per intero frame).")
        bbox = cv2.selectROI("Seleziona Area", first_frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Seleziona Area")
        x, y, w, h = [int(v) for v in bbox]
        if w == 0 or h == 0:
            x, y, w, h = 0, 0, first_frame.shape[1], first_frame.shape[0]

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("3) Rendering 3D...")
    plotter = pv.Plotter(title="Scansione Rene - Disposizione Spaziale 3D")
    plotter.add_axes()

    total_csv_frames = len(df)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= total_csv_frames:
            break

        trim_edges = max(0, int(args.trim_edges))
        in_stable_interval = trim_edges <= frame_idx < (total_csv_frames - trim_edges)

        if frame_idx % max(1, args.step_frame) == 0 and in_stable_interval:
            frame_cropped = frame[y:y + h, x:x + w]
            frame_rgb = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
            h_px, w_px, _ = frame_rgb.shape

            width_mm = w_px * args.mm_per_pixel_x * args.frame_size_gain
            height_mm = h_px * args.mm_per_pixel_z * args.frame_size_gain

            tex = pv.Texture(frame_rgb)

            # Piano iniziale nel piano X-Y, con normale lungo asse +Z.
            plane = pv.Plane(
                center=(0.0, 0.0, 0.0),
                direction=(0.0, 0.0, 1.0),
                i_size=width_mm,
                j_size=height_mm,
                i_resolution=1,
                j_resolution=1,
            )

            # Convenzione coerente con normale Z:
            # - pitch -> rotazione attorno a X
            # - roll  -> rotazione attorno a Y
            # - yaw   -> rotazione attorno a Z
            plane.rotate_x(float(pitch_deg[frame_idx]), point=(0.0, 0.0, 0.0), inplace=True)
            plane.rotate_y(float(roll_deg[frame_idx]), point=(0.0, 0.0, 0.0), inplace=True)
            plane.rotate_z(float(yaw_deg[frame_idx]), point=(0.0, 0.0, 0.0), inplace=True)

            plane.translate(
                (float(pos_x[frame_idx]), float(pos_y[frame_idx]), float(pos_z[frame_idx])),
                inplace=True,
            )

            plotter.add_mesh(plane, texture=tex, opacity=args.mesh_opacity, show_edges=False)

            if frame_idx % (max(1, args.step_frame) * 20) == 0:
                print(f"   > Frame {frame_idx}/{total_csv_frames}")

        frame_idx += 1

    cap.release()
    print("4) Visualizzazione...")
    plotter.set_background("white")
    if args.save_image:
        out_path = Path(args.save_image)
        if not out_path.is_absolute():
            out_path = BASE_DIR / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"   > Chiudi la finestra: verra' salvato uno screenshot in {out_path}")
        # Usa il salvataggio nativo di PyVista durante show(), piu' affidabile
        # rispetto a screenshot() chiamato dopo la chiusura della finestra.
        plotter.show(screenshot=str(out_path))
        print(f"   > Immagine salvata: {out_path}")
    else:
        plotter.show()


if __name__ == "__main__":
    main()
