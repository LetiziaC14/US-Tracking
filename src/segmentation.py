import logging
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torchvision import transforms


def _repack_checkpoint_with_prefix(src_path: str) -> str:
    fd, fixed_path = tempfile.mkstemp(suffix=".pth")
    os.close(fd)
    root = "checkpoint"
    with zipfile.ZipFile(src_path, "r") as zin, zipfile.ZipFile(
        fixed_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            out_name = f"{root}/{info.filename}"
            zout.writestr(out_name, data)
    return fixed_path


def _load_checkpoint_robust(model_path: str, map_location: torch.device):
    try:
        return torch.load(model_path, map_location=map_location)
    except RuntimeError as exc:
        if "file in archive is not in a subdirectory" not in str(exc):
            raise
        logging.warning("Checkpoint zip non standard rilevato. Riparazione in corso...")
        fixed_path = _repack_checkpoint_with_prefix(model_path)
        try:
            return torch.load(fixed_path, map_location=map_location)
        finally:
            if os.path.exists(fixed_path):
                os.remove(fixed_path)


def _build_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def _load_model(model_path: Path, device: torch.device):
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = smp.Segformer(
        encoder_name="mit_b0",
        encoder_weights=None,
        in_channels=3,
        classes=3,
    )

    state = _load_checkpoint_robust(str(model_path), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}

    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


def _predict_mask(model, x: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1)
    return pred.squeeze(0).cpu().numpy().astype(np.uint8)


def _threshold_kidney_mask_pil(img: Image.Image, blur_ksize: int = 5, thresh: int = 180) -> np.ndarray:
    gray = np.array(img.convert("L"), dtype=np.uint8)
    if blur_ksize and blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    _, mask = cv2.threshold(gray, int(thresh), 255, cv2.THRESH_BINARY)
    return mask.astype(np.uint8)


def _list_images(input_dir: Path):
    images = sorted([p for p in input_dir.glob("*.png") if not p.name.endswith("_mask.png")])
    if not images:
        raise FileNotFoundError(f"No PNG images found in {input_dir}")
    return images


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


def _extract_video_frames(video_file: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise ValueError(f"Impossibile aprire il video: {video_file}")

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = out_dir / f"frame_{count:04d}.png"
        cv2.imwrite(str(frame_path), frame)
        count += 1
    cap.release()
    return count


def _resolve_input_frames_dir(video_file: Path, cfg: dict, output_dir: Path) -> Path:
    configured_dir = cfg.get("input_frames_dir")
    if configured_dir:
        input_dir = Path(configured_dir)
        if not input_dir.is_absolute():
            input_dir = Path.cwd() / input_dir
        return input_dir

    default_dir = video_file.parent / f"frames_{video_file.stem}"
    if default_dir.exists():
        return default_dir

    extracted_dir = output_dir.parent / f"{video_file.stem}_frames"
    _extract_video_frames(video_file, extracted_dir)
    return extracted_dir


def run_inference(video_file: Path, weights_path: str, output_dir: Path, config: dict) -> Path:
    logging.info(f"Avvio segmentazione AI (stile prediction.ipynb) dal video: {video_file.name}")

    cfg = config.get("segmentation", {})
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    img_size = int(cfg.get("image_size", 512))
    save_mode = str(cfg.get("save_mode", "binary")).strip().lower()
    target_class = int(cfg.get("target_class", 2))
    save_class_map = bool(cfg.get("save_class_map", True))
    use_threshold = bool(cfg.get("use_threshold", False))
    threshold_value = int(cfg.get("threshold_value", 140))
    threshold_blur_ksize = int(cfg.get("threshold_blur_ksize", 5))
    manual_crop = bool(cfg.get("manual_crop", False))
    crop_roi = cfg.get("crop_roi", None)

    if save_mode not in {"binary", "color"}:
        logging.warning(f"save_mode non valido '{save_mode}', uso 'binary'.")
        save_mode = "binary"

    output_dir.mkdir(parents=True, exist_ok=True)

    input_dir = _resolve_input_frames_dir(video_file=video_file, cfg=cfg, output_dir=output_dir)
    logging.info(f"Input frame directory: {input_dir}")
    images = _list_images(input_dir)

    # Crop manuale/da config applicato a tutti i frame input.
    applied_roi = None
    if crop_roi is not None:
        first_shape = np.array(Image.open(images[0]).convert("RGB")).shape[:2]
        applied_roi = _clip_crop_roi(crop_roi, first_shape)
        if applied_roi is None:
            logging.warning("crop_roi da config non valida. Ignoro il crop da config.")

    if manual_crop:
        first_rgb = np.array(Image.open(images[0]).convert("RGB"))
        first_bgr = cv2.cvtColor(first_rgb, cv2.COLOR_RGB2BGR)
        window_name = "Seleziona Area (Premi SPAZIO o INVIO per confermare)"
        logging.info("Apertura finestra crop manuale...")
        roi = cv2.selectROI(window_name, first_bgr, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(window_name)
        x, y, w, h = roi
        if w > 0 and h > 0:
            applied_roi = [int(y), int(y + h), int(x), int(x + w)]
            logging.info(f"Crop manuale confermato: {applied_roi}")
        else:
            logging.warning("Nessun crop manuale selezionato. Procedo senza crop.")
            applied_roi = applied_roi

    transform = _build_transform(img_size)
    model = None if use_threshold else _load_model(Path(weights_path), device)

    color_map = np.array(
        [
            [0, 0, 255],      # class 0: blue
            [255, 0, 0],      # class 1: red
            [160, 160, 160],  # class 2: grey
        ],
        dtype=np.uint8,
    )

    for idx, img_path in enumerate(images):
        img = Image.open(img_path).convert("RGB")
        if applied_roi:
            arr = np.array(img)
            clipped_roi = _clip_crop_roi(applied_roi, arr.shape[:2])
            if clipped_roi:
                y1, y2, x1, x2 = clipped_roi
                arr = arr[y1:y2, x1:x2]
                img = Image.fromarray(arr).convert("RGB")
        base = img_path.stem

        if use_threshold:
            pred_bin = _threshold_kidney_mask_pil(
                img, blur_ksize=threshold_blur_ksize, thresh=threshold_value
            )
            mask_to_save = pred_bin
            pred_class = None
        else:
            x = transform(img).unsqueeze(0)
            pred_class = _predict_mask(model, x, device)
            if save_mode == "color":
                mask_to_save = color_map[pred_class]
            else:
                mask_to_save = ((pred_class == target_class).astype(np.uint8) * 255)

        out_path = output_dir / f"{base}_pred_mask.png"
        Image.fromarray(mask_to_save).save(out_path)

        if save_class_map and (pred_class is not None):
            class_path = output_dir / f"{base}_pred_class.png"
            Image.fromarray(pred_class.astype(np.uint8)).save(class_path)

        if (idx + 1) % 50 == 0:
            logging.info(f"Elaborati {idx + 1}/{len(images)} frame...")

    logging.info(f"Segmentazione completata. Salvate {len(images)} maschere in {output_dir}.")
    return output_dir
