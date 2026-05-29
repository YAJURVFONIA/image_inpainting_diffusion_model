# simulate_metal_finetune.py
# Generate large paired dataset for metal artifact fine-tuning
# Creates realistic artifact images with clean ground truth and masks

import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2
from scipy.ndimage import binary_dilation
import random

# ── CONFIGURATION ──────────────────────────────────────────────────
CLEAN_DIR    = r"D:/project/processed/train/images"
OUTPUT_DIR   = r"D:/project/metal_finetune_data"
NUM_CASES    = 5000    # generate 5000 paired examples for fine-tuning
SEED         = 42
IMG_SIZE     = 256
# ───────────────────────────────────────────────────────────────────

os.makedirs(os.path.join(OUTPUT_DIR, "artifact"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "clean"),    exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "mask"),     exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)


def create_metal_shape(img_size=256):
    """
    Create realistic metal implant shapes.
    Each type mimics a real clinical implant category.
    """
    shape = random.choice([
        "pedicle_screw",      # small circle — most common spinal hardware
        "rod",                # thick diagonal line — spinal fusion rod
        "plate",              # rectangle — orthopedic plate
        "bilateral_screws",   # two circles — bilateral hardware
        "hip_prosthesis",     # large asymmetric shape
        "small_clip",         # tiny circle — surgical clip
    ])

    canvas = np.zeros((img_size, img_size), dtype=np.float32)
    margin = 40  # keep metal away from image edges

    if shape == "pedicle_screw":
        cx = random.randint(margin, img_size - margin)
        cy = random.randint(margin, img_size - margin)
        r  = random.randint(5, 12)
        cv2.circle(canvas, (cx, cy), r, 1.0, -1)

    elif shape == "rod":
        cx     = random.randint(margin + 30, img_size - margin - 30)
        cy     = random.randint(margin + 30, img_size - margin - 30)
        length = random.randint(40, 80)
        thick  = random.randint(3, 6)
        angle  = random.uniform(-45, 45)
        x1 = int(cx + length/2 * np.cos(np.radians(angle)))
        y1 = int(cy + length/2 * np.sin(np.radians(angle)))
        x2 = int(cx - length/2 * np.cos(np.radians(angle)))
        y2 = int(cy - length/2 * np.sin(np.radians(angle)))
        x1,y1 = np.clip(x1,0,img_size-1), np.clip(y1,0,img_size-1)
        x2,y2 = np.clip(x2,0,img_size-1), np.clip(y2,0,img_size-1)
        cv2.line(canvas, (x1,y1), (x2,y2), 1.0, thick)

    elif shape == "plate":
        cx = random.randint(margin+20, img_size-margin-20)
        cy = random.randint(margin+20, img_size-margin-20)
        w  = random.randint(20, 50)
        h  = random.randint(5,  12)
        angle = random.uniform(-30, 30)
        rect_pts = cv2.boxPoints((
            (float(cx), float(cy)),
            (float(w),  float(h)),
            float(angle)
        ))
        rect_pts = np.clip(rect_pts.astype(np.int32), 0, img_size-1)
        cv2.fillPoly(canvas, [rect_pts], 1.0)

    elif shape == "bilateral_screws":
        sep = random.randint(40, 80)
        cx1 = img_size//2 - sep//2
        cx2 = img_size//2 + sep//2
        cy  = random.randint(margin + 20, img_size - margin - 20)
        r   = random.randint(5, 10)
        cx1 = np.clip(cx1, margin, img_size-margin)
        cx2 = np.clip(cx2, margin, img_size-margin)
        cv2.circle(canvas, (cx1, cy), r, 1.0, -1)
        cv2.circle(canvas, (cx2, cy), r, 1.0, -1)

    elif shape == "hip_prosthesis":
        # Simplified hip stem — elongated oval
        cx = random.randint(margin+30, img_size-margin-30)
        cy = random.randint(margin+30, img_size-margin-30)
        cv2.ellipse(
            canvas, (cx, cy),
            (random.randint(10, 18), random.randint(20, 35)),
            random.uniform(-20, 20), 0, 360, 1.0, -1
        )

    elif shape == "small_clip":
        cx = random.randint(margin, img_size-margin)
        cy = random.randint(margin, img_size-margin)
        r  = random.randint(3, 6)
        cv2.circle(canvas, (cx, cy), r, 1.0, -1)

    return canvas


def simulate_beam_hardening_streaks(metal_mask, img_size=256):
    """
    Simulate beam hardening streak artifacts using Radon-like projection.

    Real CT beam hardening causes bright and dark streaks that radiate
    from the metal in specific angular patterns corresponding to the
    projection angles used during scanning. This simplified model
    captures the key visual characteristics.
    """
    streaks = np.zeros((img_size, img_size), dtype=np.float32)
    center  = img_size // 2

    # Number of projection angles — more angles = more realistic but slower
    num_angles = 90
    streak_intensity = random.uniform(0.4, 0.9)

    for angle_idx in range(num_angles):
        theta = np.pi * angle_idx / num_angles
        dx    = np.cos(theta)
        dy    = np.sin(theta)

        # Check if any metal exists along this projection angle
        for offset in range(-img_size//2, img_size//2, 3):
            px = -dy * offset
            py =  dx * offset

            # Sample metal along ray
            ray_metal = 0.0
            n_steps   = img_size
            for step in range(0, n_steps, 2):
                t  = step - n_steps // 2
                rx = int(center + px + dx * t)
                ry = int(center + py + dy * t)
                if 0 <= rx < img_size and 0 <= ry < img_size:
                    ray_metal += metal_mask[ry, rx]

            if ray_metal > 0:
                # Add streak along this ray — alternating bright/dark bands
                for step in range(n_steps):
                    t  = step - n_steps // 2
                    rx = int(center + px + dx * t)
                    ry = int(center + py + dy * t)
                    if (0 <= rx < img_size and 0 <= ry < img_size
                            and metal_mask[ry, rx] == 0):
                        # Sinusoidal pattern creates bright/dark bands
                        val = streak_intensity * np.sin(step * 0.15) * \
                              (ray_metal / 3.0)
                        streaks[ry, rx] += val

    # Normalize and add noise for realism
    if np.abs(streaks).max() > 0:
        streaks = streaks / np.abs(streaks).max()

    return streaks


def insert_metal_and_streaks(clean_img, metal_mask, streaks):
    """
    Combine clean CT + metal object + streak artifacts into
    a realistic artifact-corrupted image.
    """
    img = clean_img.astype(np.float32)

    # Add streak artifacts — positive streaks brighten, negative darken
    bright_component = np.clip(streaks,  0, 1) * random.uniform(50, 80)
    dark_component   = np.clip(streaks, -1, 0) * random.uniform(40, 70)
    img = img + bright_component + dark_component

    # Add metal object itself as saturated white
    img[metal_mask > 0.5] = 255.0

    # Add a small bright halo around metal (beam hardening boundary effect)
    halo_mask = binary_dilation(
        (metal_mask > 0.5).astype(np.uint8), iterations=2
    ).astype(np.float32)
    halo_mask[metal_mask > 0.5] = 0  # exclude the metal itself
    img += halo_mask * random.uniform(20, 40)

    return np.clip(img, 0, 255).astype(np.uint8)


def create_inpaint_mask(metal_mask, streaks, img_size=256):
    """
    Create an inpainting mask that covers:
    1. The metal object itself
    2. The strongest streak artifact regions
    3. A small dilation margin for smooth boundary transitions
    """
    # Metal object
    metal_binary = (metal_mask > 0.5).astype(np.uint8)

    # Strong streaks only — threshold to avoid masking faint regions
    streak_threshold = 0.25
    streak_binary    = (np.abs(streaks) > streak_threshold).astype(np.uint8)

    # Combine
    combined = np.maximum(metal_binary, streak_binary)

    # Dilate for smooth boundary
    mask = binary_dilation(combined, iterations=5).astype(np.uint8) * 255

    return mask


# ── Find suitable lung-level slices ─────────────────────────────────

print("Scanning for lung-level slices...")
all_files = sorted([f for f in os.listdir(CLEAN_DIR) if f.endswith(".png")])
lung_files = []

for f in tqdm(all_files):
    img = np.array(Image.open(os.path.join(CLEAN_DIR, f)))
    dark_frac = (img < 50).sum() / (IMG_SIZE * IMG_SIZE)
    if dark_frac > 0.20:   # lung slices have significant dark air regions
        lung_files.append(f)

print(f"Found {len(lung_files)} lung-level slices.")
print(f"Generating {NUM_CASES} metal artifact pairs...\n")

if len(lung_files) < NUM_CASES:
    # If not enough lung files, allow repeating with different metal shapes
    lung_files = lung_files * (NUM_CASES // len(lung_files) + 1)

generated = 0
pbar = tqdm(total=NUM_CASES)

for idx in range(NUM_CASES):
    fname = lung_files[idx % len(lung_files)]
    clean = np.array(Image.open(os.path.join(CLEAN_DIR, fname)))

    # Generate metal shape
    metal_mask = create_metal_shape(img_size=IMG_SIZE)

    # Simulate streaks (skip for ~30% of cases — not all implants cause
    # visible streaks depending on size and material)
    if random.random() > 0.3:
        streaks = simulate_beam_hardening_streaks(metal_mask, img_size=IMG_SIZE)
    else:
        streaks = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    # Create artifact image
    artifact = insert_metal_and_streaks(clean, metal_mask, streaks)

    # Create inpainting mask
    mask = create_inpaint_mask(metal_mask, streaks, img_size=IMG_SIZE)

    # Skip if mask is too large (>20% coverage) — would be unrealistic
    coverage = (mask > 0).sum() / (IMG_SIZE * IMG_SIZE)
    if coverage > 0.20:
        continue

    # Save
    base = f"metal_{idx:05d}.png"
    Image.fromarray(artifact).save(os.path.join(OUTPUT_DIR, "artifact", base))
    Image.fromarray(clean).save(   os.path.join(OUTPUT_DIR, "clean",    base))
    Image.fromarray(mask).save(    os.path.join(OUTPUT_DIR, "mask",     base))

    generated += 1
    pbar.update(1)

    if generated >= NUM_CASES:
        break

pbar.close()
print(f"\nGenerated {generated} paired examples.")
print(f"Output: {OUTPUT_DIR}")

# Print coverage statistics
masks_dir = os.path.join(OUTPUT_DIR, "mask")
coverages = []
for f in os.listdir(masks_dir):
    m = np.array(Image.open(os.path.join(masks_dir, f)))
    coverages.append((m > 0).sum() / (IMG_SIZE * IMG_SIZE) * 100)

print(f"Mask coverage — mean: {np.mean(coverages):.1f}%  "
      f"min: {np.min(coverages):.1f}%  max: {np.max(coverages):.1f}%")