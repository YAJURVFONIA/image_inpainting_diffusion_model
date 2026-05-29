# detect_metal_masks.py
# Automatically detect metal artifacts in real CT slices
# and generate inpainting masks

import os
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label
from tqdm import tqdm
import cv2

# ── CONFIGURATION ──────────────────────────────────────────────
# Point this at whatever folder contains your real metal artifact CTs
# preprocessed to 256x256 PNG using the same windowing as training
INPUT_DIR   = r"D:/project/real_metal_cts"
OUTPUT_IMG  = r"D:/project/metal_artifact_test/artifact"
OUTPUT_MASK = r"D:/project/metal_artifact_test/mask"

# After HU windowing [-1000, +400] → [0, 255]:
# Metal objects (implants) appear at 240–255 brightness
# Normal bright structures (bone) appear at 180–230
# This threshold separates metal from bone
METAL_THRESHOLD  = 242
MIN_METAL_PIXELS = 30     # ignore tiny bright spots (noise)
DILATION_ITERS   = 20     # generous dilation to cover streaks
# ───────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_IMG,  exist_ok=True)
os.makedirs(OUTPUT_MASK, exist_ok=True)

found = 0
clean = 0

for fname in tqdm(os.listdir(INPUT_DIR)):
    if not fname.endswith(".png"):
        continue

    img = np.array(Image.open(os.path.join(INPUT_DIR, fname)))

    # Step 1: threshold for metal-bright pixels
    metal_binary = (img >= METAL_THRESHOLD).astype(np.uint8)

    # Step 2: remove isolated single pixels (noise)
    # Keep only connected components above minimum size
    labeled, num_features = label(metal_binary)
    cleaned = np.zeros_like(metal_binary)
    for region_id in range(1, num_features + 1):
        region = (labeled == region_id)
        if region.sum() >= MIN_METAL_PIXELS:
            cleaned[region] = 1

    if cleaned.sum() == 0:
        clean += 1
        continue

    # Step 3: detect streak artifacts radiating from metal
    # Streaks appear as bright lines extending from the metal region
    # Use Hough line detection on the bright pixel map
    bright_map = (img > 200).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(
        bright_map,
        rho=1,
        theta=np.pi/180,
        threshold=30,
        minLineLength=20,
        maxLineGap=10
    )

    streak_mask = np.zeros_like(metal_binary)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(streak_mask, (x1, y1), (x2, y2), 1, 3)

    # Step 4: combine metal object + streak lines
    combined = np.maximum(cleaned, streak_mask)

    # Step 5: dilate generously to cover transition zones
    mask = binary_dilation(
        combined, iterations=DILATION_ITERS
    ).astype(np.uint8) * 255

    # Save
    import shutil
    shutil.copy(
        os.path.join(INPUT_DIR, fname),
        os.path.join(OUTPUT_IMG, fname)
    )
    Image.fromarray(mask).save(os.path.join(OUTPUT_MASK, fname))
    found += 1

print(f"Metal artifact slices found : {found}")
print(f"Clean slices (no metal)     : {clean}")