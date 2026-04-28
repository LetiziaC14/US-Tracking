import os
import tempfile
import zipfile
import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image
from torchvision import transforms

# --- FUNZIONI DI UTILITA' PER CARICAMENTO PESI ---
def _repack_checkpoint_with_prefix(src_path: str) -> str:
    fd, fixed_path = tempfile.mkstemp(suffix=".pth")
    os.close(fd)
    root = "checkpoint"
    with zipfile.ZipFile(src_path, "r") as zin, zipfile.ZipFile(fixed_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            out_name = f"{root}/{info.filename}"
            zout.writestr(out_name, data)
    return fixed_path

def _load_checkpoint_robust(model_path: str, map_location: torch.device):
    try:
        return torch.load(model_path, map_location=map_location)
    except RuntimeError as e:
        if "file in archive is not in a subdirectory" not in str(e):
            raise
        logging.warning("Checkpoint zip non standard rilevato. Riparazione in corso...")
        fixed_path = _repack_checkpoint_with_prefix(model_path)
        try:
            return torch.load(fixed_path, map_location=map_location)
        finally:
            if os.path.exists(fixed_path):
                os.remove(fixed_path)

def _clip_crop_roi(crop_roi: Sequence[int], frame_shape: Tuple[int, int]) -> Optional[list]:
    if not crop_roi or len(crop_roi) != 4:
        return None

    frame_h, frame_w = frame_shape
    try:
        y1, y2, x1, x2 = [int(v) for v in crop_roi]
    except (TypeError, ValueError):
        return None

    y1 = max(0, min(y1, frame_h))
    y2 = max(0, min(y2, frame_h))
    x1 = max(0, min(x1, frame_w))
    x2 = max(0, min(x2, frame_w))

    if y2 <= y1 or x2 <= x1:
        return None
    return [y1, y2, x1, x2]

def _estimate_auto_crop_roi(cap: cv2.VideoCapture, total_frames: int, cfg: dict) -> Optional[list]:
    if total_frames <= 0:
        return None

    sample_frames = max(1, int(cfg.get("auto_crop_sample_frames", 24)))
    intensity_ratio = float(cfg.get("auto_crop_intensity_ratio", 0.25))
    min_threshold = float(cfg.get("auto_crop_min_threshold", 5.0))
    margin_px = max(0, int(cfg.get("auto_crop_margin_px", 8)))
    min_size_ratio = float(cfg.get("auto_crop_min_size_ratio", 0.25))
    min_size_ratio = min(max(min_size_ratio, 0.05), 1.0)

    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if frame_h <= 0 or frame_w <= 0:
        return None

    step = max(total_frames // sample_frames, 1)
    frame_indices = list(range(0, total_frames, step))[:sample_frames]
    rois = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        col_means = gray.mean(axis=0)
        row_means = gray.mean(axis=1)

        col_thr = max(min_threshold, float(col_means.max()) * intensity_ratio)
        row_thr = max(min_threshold, float(row_means.max()) * intensity_ratio)

        active_cols = np.where(col_means >= col_thr)[0]
        active_rows = np.where(row_means >= row_thr)[0]

        if active_cols.size == 0 or active_rows.size == 0:
            continue

        y1 = int(active_rows[0])
        y2 = int(active_rows[-1]) + 1
        x1 = int(active_cols[0])
        x2 = int(active_cols[-1]) + 1
        rois.append((y1, y2, x1, x2))

    if not rois:
        return None

    roi_arr = np.array(rois, dtype=np.float32)
    y1, y2, x1, x2 = np.round(np.median(roi_arr, axis=0)).astype(int)

    y1 = max(0, y1 - margin_px)
    y2 = min(frame_h, y2 + margin_px)
    x1 = max(0, x1 - margin_px)
    x2 = min(frame_w, x2 + margin_px)

    min_h = max(1, int(round(frame_h * min_size_ratio)))
    min_w = max(1, int(round(frame_w * min_size_ratio)))

    if (y2 - y1) < min_h:
        cy = (y1 + y2) // 2
        y1 = max(0, cy - (min_h // 2))
        y2 = min(frame_h, y1 + min_h)
        y1 = max(0, y2 - min_h)

    if (x2 - x1) < min_w:
        cx = (x1 + x2) // 2
        x1 = max(0, cx - (min_w // 2))
        x2 = min(frame_w, x1 + min_w)
        x1 = max(0, x2 - min_w)

    return _clip_crop_roi([y1, y2, x1, x2], (frame_h, frame_w))

def _count_large_components(binary_mask: np.ndarray, min_area_px: int) -> int:
    if binary_mask is None or binary_mask.size == 0:
        return 0
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    count = 0
    for comp_idx in range(1, num_labels):
        area = int(stats[comp_idx, cv2.CC_STAT_AREA])
        if area >= min_area_px:
            count += 1
    return count

def _extract_top_components(
    binary_mask: np.ndarray,
    target_count: int,
    min_area_px: int,
    max_area_px: int,
    max_aspect_ratio: float,
    border_margin_px: int,
) -> Tuple[np.ndarray, int]:
    h, w = binary_mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)

    ranked_components = []
    for comp_idx in range(1, num_labels):
        x = int(stats[comp_idx, cv2.CC_STAT_LEFT])
        y = int(stats[comp_idx, cv2.CC_STAT_TOP])
        cw = int(stats[comp_idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[comp_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[comp_idx, cv2.CC_STAT_AREA])

        if area < min_area_px or area > max_area_px:
            continue
        if x <= border_margin_px or y <= border_margin_px:
            continue
        if (x + cw) >= (w - border_margin_px) or (y + ch) >= (h - border_margin_px):
            continue

        aspect = max(cw / max(ch, 1), ch / max(cw, 1))
        if aspect > max_aspect_ratio:
            continue

        ranked_components.append((area, comp_idx))

    ranked_components.sort(reverse=True)
    kept = ranked_components[:target_count]

    out_mask = np.zeros_like(binary_mask, dtype=np.uint8)
    for _, comp_idx in kept:
        out_mask[labels == comp_idx] = 1

    return out_mask, len(ranked_components)

def _recover_secondary_structure(pred_mask: np.ndarray, probs: np.ndarray, cfg: dict) -> np.ndarray:
    if pred_mask.ndim != 2 or probs.ndim != 3:
        return pred_mask

    enable_recovery = cfg.get("recover_secondary_structure", True)
    if not enable_recovery:
        return pred_mask

    target_components = max(1, int(cfg.get("recover_target_components", 2)))
    min_area_px = max(1, int(cfg.get("recover_min_area_px", 120)))

    existing_fg = ((pred_mask == 0) | (pred_mask == 1)).astype(np.uint8)
    existing_count = _count_large_components(existing_fg, min_area_px)
    if existing_count >= target_components:
        return pred_mask

    vessel_class_idx = int(cfg.get("recover_class_index", 0))
    if vessel_class_idx < 0 or vessel_class_idx >= probs.shape[0]:
        vessel_class_idx = 0

    prob_threshold = float(cfg.get("recover_prob_threshold", 0.10))
    prob_threshold = min(max(prob_threshold, 0.01), 0.99)

    candidate = (probs[vessel_class_idx] >= prob_threshold).astype(np.uint8)

    open_kernel = max(1, int(cfg.get("recover_open_kernel", 3)))
    close_kernel = max(1, int(cfg.get("recover_close_kernel", 5)))
    if open_kernel % 2 == 0:
        open_kernel += 1
    if close_kernel % 2 == 0:
        close_kernel += 1

    if open_kernel > 1:
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((open_kernel, open_kernel), np.uint8))
    if close_kernel > 1:
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((close_kernel, close_kernel), np.uint8))

    max_area_px = max(min_area_px, int(cfg.get("recover_max_area_px", int(pred_mask.size))))
    max_aspect_ratio = max(1.0, float(cfg.get("recover_max_aspect_ratio", 4.2)))
    border_margin_px = max(0, int(cfg.get("recover_border_margin_px", 1)))

    rescued_mask, candidate_count = _extract_top_components(
        binary_mask=candidate,
        target_count=target_components,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        max_aspect_ratio=max_aspect_ratio,
        border_margin_px=border_margin_px,
    )

    if candidate_count <= existing_count:
        return pred_mask

    refined = pred_mask.copy()
    refined[rescued_mask.astype(bool)] = np.uint8(vessel_class_idx)
    return refined

def _merge_foreground_keep_background(pred_mask: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Unisce le classi di foreground in un'unica classe e mantiene il background invariato.
    Default: foreground -> 0 (blu), background -> 2.
    """
    if pred_mask.ndim != 2:
        return pred_mask

    merge_enabled = cfg.get("merge_to_two_classes", True)
    if not merge_enabled:
        return pred_mask

    foreground_class_idx = int(cfg.get("merge_foreground_class_index", cfg.get("merge_blue_class_index", 0)))
    background_class_idx = int(cfg.get("merge_background_class_index", 2))

    if foreground_class_idx == background_class_idx:
        return pred_mask

    merged = np.full_like(pred_mask, np.uint8(foreground_class_idx), dtype=np.uint8)
    merged[pred_mask == background_class_idx] = np.uint8(background_class_idx)
    return merged

# --- FUNZIONE PRINCIPALE DELLA PIPELINE ---
def run_inference(video_file: Path, weights_path: str, output_dir: Path, config: dict) -> Path:
    logging.info(f"Avvio segmentazione AI dal video: {video_file.name}")
    
    cfg = config.get("segmentation", {})
    device_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    
    # Lettura parametri dal config
    manual_crop = cfg.get("manual_crop", False)
    crop_roi = cfg.get("crop_roi", None)
    auto_crop = cfg.get("auto_crop", True)
    
    # 1. Inizializzazione Modello
    logging.info(f"Caricamento modello Segformer su dispositivo: {device}")
    model = smp.Segformer(encoder_name="mit_b0", encoder_weights=None, in_channels=3, classes=3)
    checkpoint = _load_checkpoint_robust(str(weights_path), map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    image_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((cfg.get("image_size", 512), cfg.get("image_size", 512))),
        transforms.ToTensor(),
    ])

    output_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise ValueError(f"Impossibile aprire il video: {video_file}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    if crop_roi is not None:
        clipped = _clip_crop_roi(crop_roi, (frame_h, frame_w))
        if clipped is None:
            logging.warning("crop_roi da config non valida o fuori dai limiti. Ignoro il crop manuale da config.")
            crop_roi = None
        else:
            crop_roi = clipped

    # --- INTERFACCIA CROP MANUALE ---
    if manual_crop and total_frames > 0:
        ret, first_frame = cap.read()
        if ret:
            logging.info("Apertura finestra di Crop. Disegna il rettangolo e premi SPAZIO o INVIO.")
            window_name = "Seleziona Area (Premi SPAZIO per confermare)"
            
            # Apre l'interfaccia interattiva
            roi = cv2.selectROI(window_name, first_frame, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow(window_name)
            
            x, y, w, h = roi
            if w > 0 and h > 0:
                crop_roi = [y, y+h, x, x+w]
                logging.info(f"Area di ritaglio confermata: {crop_roi}")
            else:
                logging.warning("Nessun rettangolo disegnato. Procedo con l'immagine intera.")
            
            # Riavvolge il video al primo frame per non perderlo durante l'inferenza
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # --- ELABORAZIONE VIDEO ---
    logging.info(f"Inizio inferenza su {total_frames} frame...")
    frame_idx = 0
    saved_count = 0

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break 
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Applica il crop se definito
            if crop_roi and len(crop_roi) == 4:
                clipped_roi = _clip_crop_roi(crop_roi, frame_rgb.shape[:2])
                if clipped_roi:
                    y1, y2, x1, x2 = clipped_roi
                    frame_rgb = frame_rgb[y1:y2, x1:x2]
             
            input_tensor = image_transform(frame_rgb).unsqueeze(0).to(device)
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            probs_np = probs.squeeze(0).cpu().numpy().astype(np.float32)
            pred_mask = np.argmax(probs_np, axis=0).astype(np.uint8)
            pred_mask = _recover_secondary_structure(pred_mask, probs_np, cfg)
            pred_mask = _merge_foreground_keep_background(pred_mask, cfg)
             
            # Salva la maschera con foreground unificato e background invariato.
            # Default: foreground=0 (blue), background=2 (grey).
            #mask_filename = f"frame_{frame_idx:04d}_pred_mask.png"
            #Image.fromarray(pred_mask).save(output_dir / mask_filename)

            # Salva anche una preview colorata per ispezione visiva rapida.
            # Mappatura: 0=blue, 1=red, 2=grey.
            color_map = np.array(
                [
                    [0, 0, 255],      # class 0
                    [255, 0, 0],      # class 1
                    [160, 160, 160],  # class 2
                ],
                dtype=np.uint8,
            )
            vis_mask = color_map[pred_mask]
            vis_filename = f"frame_{frame_idx:04d}_pred_mask_vis.png"
            Image.fromarray(vis_mask).save(output_dir / vis_filename)
            
            saved_count += 1
            frame_idx += 1
            
            if frame_idx % 50 == 0:
                logging.info(f"Elaborati {frame_idx}/{total_frames} frame...")

    cap.release()
    logging.info(f"Segmentazione completata. Salvate {saved_count} maschere.")
    return output_dir
