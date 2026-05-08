import cv2
import numpy as np
import os
import glob
from pathlib import Path


def get_sorted_files(directory):
    """
    Returns a sorted list of PNG file paths from the directory.
    """
    pattern = os.path.join(directory, '*.png')
    files = glob.glob(pattern)
    # Sort files to ensure sequential order (crucial for reconstruction)
    return sorted(files)

def read_image(filepath):
    """
    Reads a PNG image from a path.
    Returns a numpy array (grayscale, uint8).
    """
    img = cv2.imread(filepath)
    if img is None:
        return None
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def find_crop_coordinates(input_dir: Path):
    """
    Helper to visually find crop coordinates using the first frame in the folder.
    """
    files = get_sorted_files(input_dir)

    if not files:
        print(f"Error: No PNG images found in {input_dir}")
        return

    # Read the first frame
    first_file = files[0]
    print(f"Opening first frame for reference: {os.path.basename(first_file)}")
    frame = read_image(first_file)

    if frame is None:
        print("Error: Could not read the first image.")
        return

    print("--- INSTRUCTIONS ---")
    print("1. A window will open showing the first frame.")
    print("2. Click and drag to draw a box around the ultrasound cone.")
    print("3. Press ENTER or SPACE to confirm.")
    print("4. The script will print the [y1, y2, x1, x2] for you.")

    # Select ROI function
    # Note: cv2.selectROI expects BGR, so we convert back for visualization only
    vis_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    roi = cv2.selectROI("Select Crop Region", vis_frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    # ROI returns (x, y, w, h)
    x, y, w, h = roi

    # Handle case where user cancels (w=0, h=0)
    if w == 0 or h == 0:
        print("\n❌ Selection cancelled. No coordinates generated.")
    else:
        print(f"\n✅ COPY THIS TO CONFIG -> CROP_BOX = [{y}, {y+h}, {x}, {x+w}]")


def select_manual_crop_box(input_dir: Path):
    """
    Opens the first frame and lets the user select an ROI.
    Returns crop box as [y1, y2, x1, x2] or None if cancelled.
    """
    files = get_sorted_files(input_dir)
    if not files:
        print(f"Error: No PNG images found in {input_dir}")
        return None

    first_file = files[0]
    frame = read_image(first_file)
    if frame is None:
        print(f"Error: Could not read first image: {first_file}")
        return None

    print("--- MANUAL CROP ---")
    print(f"Reference frame: {os.path.basename(first_file)}")
    print("Draw ROI and press ENTER/SPACE to confirm. ESC to cancel.")

    vis_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    x, y, w, h = cv2.selectROI(
        "Manual Crop - Select ROI",
        vis_frame,
        showCrosshair=True,
        fromCenter=False
    )
    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        print("Manual crop cancelled.")
        return None

    y1 = int(y)
    y2 = int(y + h)
    x1 = int(x)
    x2 = int(x + w)
    return [y1, y2, x1, x2]

def run_preprocessing(input_dir: Path, output_dir: Path, config: dict):
    os.makedirs(output_dir, exist_ok=True)
    crop_box = config.get("crop_box", None)
    target_size = config.get("target_size", None)
    files = get_sorted_files(input_dir)
    total_files = len(files)

    if total_files == 0:
        print(f"Error: No PNG images found in {input_dir}")
        return

    print(f"Found {total_files} frames in: {input_dir}")
    print("Starting preprocessing...")

    count = 0
    for filepath in files:
        # 1. Read Image
        gray = read_image(filepath)

        if gray is None:
            print(f"Skipping unreadable file: {filepath}")
            continue

        # 2. Crop
        if crop_box:
            y1, y2, x1, x2 = crop_box
            roi = gray[y1:y2, x1:x2]
        else:
            roi = gray

        # 3. Denoise (Gaussian Blur)
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)

        # 4. Resize (Optional)
        if target_size:
            final_frame = cv2.resize(blurred, target_size)
        else:
            final_frame = blurred

        # 5. Save Frame
        # We ensure filenames are sequential (frame_0000.png) regardless of input names
        filename = os.path.join(output_dir, f"frame_{count:04d}.png")
        cv2.imwrite(filename, final_frame)

        count += 1
        if count % 50 == 0:
            print(f"Processed {count}/{total_files} frames...")

    print(f"Done! Saved {count} frames to '{output_dir}'")

