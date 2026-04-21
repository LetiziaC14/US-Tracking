import os
import tempfile
import zipfile
import logging
from pathlib import Path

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

# --- FUNZIONE PRINCIPALE DELLA PIPELINE ---
def run_inference(video_file: Path, weights_path: str, output_dir: Path, config: dict) -> Path:
    logging.info(f"Avvio segmentazione AI dal video: {video_file.name}")
    
    cfg = config.get("segmentation", {})
    device_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    
    # Lettura parametri dal config
    manual_crop = cfg.get("manual_crop", False)
    crop_roi = cfg.get("crop_roi", None)
    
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
                y1, y2, x1, x2 = crop_roi
                frame_rgb = frame_rgb[y1:y2, x1:x2]
            
            input_tensor = image_transform(frame_rgb).unsqueeze(0).to(device)
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_mask = torch.argmax(probs, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            
            mask_filename = f"frame_{frame_idx:04d}_pred_mask.png"
            Image.fromarray(pred_mask).save(output_dir / mask_filename)
            
            saved_count += 1
            frame_idx += 1
            
            if frame_idx % 50 == 0:
                logging.info(f"Elaborati {frame_idx}/{total_frames} frame...")

    cap.release()
    logging.info(f"Segmentazione completata. Salvate {saved_count} maschere.")
    return output_dir