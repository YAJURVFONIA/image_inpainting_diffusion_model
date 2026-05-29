# simulate_metal_artifacts.py — updated with 4 mask types
# Mask types:
#   standard          — small screw / rod / plate (your original)
#   wide              — bilateral hip prostheses / large spinal hardware
#   alternating_lines — beam hardening streak pattern
#   expanded          — large orthopedic plate / rod with big dilation

import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2
from scipy.ndimage import binary_dilation
import random

# ── CONFIGURATION ─────────────────────────────────────────────────────────
CLEAN_DIR  = r"D:/project/processed/test/images"
OUTPUT_DIR = r"D:/project/metal_artifact_test"
NUM_CASES  = 100     # total cases to generate across all mask types
SEED       = 42
IMG_SIZE   = 256
# ──────────────────────────────────────────────────────────────────────────

os.makedirs(os.path.join(OUTPUT_DIR, "artifact"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "clean"),    exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "mask"),     exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)


# ══════════════════════════════════════════════════════════════════════════
#  MASK GENERATOR 1 — Standard (your original function, unchanged)
# ══════════════════════════════════════════════════════════════════════════

def create_metal_and_mask(img_size=256):
    """
    Small, realistic metal implant shape — screw, rod, or small plate.
    Mask coverage: ~2–8%
    Clinically represents: pedicle screws, surgical clips, small implants.
    """
    canvas = np.zeros((img_size, img_size), dtype=np.uint8)
    shape  = random.choice(["screw", "rod", "small_plate"])

    cx = random.randint(60, img_size - 60)
    cy = random.randint(60, img_size - 60)

    if shape == "screw":
        r = random.randint(5, 10)
        cv2.circle(canvas, (cx, cy), r, 255, -1)

    elif shape == "rod":
        length    = random.randint(20, 45)
        thickness = random.randint(3, 5)
        angle     = random.uniform(0, 180)
        x1 = int(cx + length/2 * np.cos(np.radians(angle)))
        y1 = int(cy + length/2 * np.sin(np.radians(angle)))
        x2 = int(cx - length/2 * np.cos(np.radians(angle)))
        y2 = int(cy - length/2 * np.sin(np.radians(angle)))
        x1, y1 = np.clip(x1, 0, img_size-1), np.clip(y1, 0, img_size-1)
        x2, y2 = np.clip(x2, 0, img_size-1), np.clip(y2, 0, img_size-1)
        cv2.line(canvas, (x1, y1), (x2, y2), 255, thickness)

    elif shape == "small_plate":
        w  = random.randint(15, 30)
        h  = random.randint(4, 8)
        x1 = max(0, cx - w//2)
        y1 = max(0, cy - h//2)
        x2 = min(img_size-1, cx + w//2)
        y2 = min(img_size-1, cy + h//2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), 255, -1)

    metal_binary = (canvas > 0).astype(np.uint8)
    mask = binary_dilation(metal_binary, iterations=6).astype(np.uint8) * 255

    return canvas, mask


# ══════════════════════════════════════════════════════════════════════════
#  MASK GENERATOR 2 — Wide (NEW)
# ══════════════════════════════════════════════════════════════════════════

def generate_wide_mask(img_size=256):
    """
    Two large oval shapes separated across the image center.
    Mask coverage: ~20–35%
    Clinically represents: bilateral hip prostheses, bilateral pedicle
    screw systems — the most common source of large metal artifacts
    in pelvic and lumbar CT scans.
    """
    mask = np.zeros((img_size, img_size), dtype=np.uint8)

    cy  = np.random.randint(img_size//3, 2*img_size//3)
    sep = np.random.randint(60, 100)
    cx1 = img_size//2 - sep//2
    cx2 = img_size//2 + sep//2
    rx  = np.random.randint(18, 32)
    ry  = np.random.randint(22, 40)
    angle = np.random.uniform(-15, 15)

    cv2.ellipse(mask, (cx1, cy), (rx, ry), angle, 0, 360, 255, -1)
    cv2.ellipse(mask, (cx2, cy), (rx, ry), angle, 0, 360, 255, -1)

    # Connect with a crossbar if implants are close (spinal connector rod)
    if sep < 80:
        cv2.rectangle(
            mask,
            (cx1 + rx, cy - 4),
            (cx2 - rx, cy + 4),
            255, -1
        )

    mask = binary_dilation(
        mask > 0, iterations=6
    ).astype(np.uint8) * 255

    return mask


# ══════════════════════════════════════════════════════════════════════════
#  MASK GENERATOR 3 — Alternating Lines (NEW)
# ══════════════════════════════════════════════════════════════════════════

def generate_alternating_lines_mask(img_size=256):
    """
    Parallel streak lines radiating from a central metal object.
    Mask coverage: ~15–30%
    Clinically represents: beam hardening streak artifacts — the most
    characteristic pattern seen in CT around dense metal implants.
    Streak lines radiate outward in multiple directions matching CT
    projection angles, making this the most physically accurate mask type.
    """
    mask       = np.zeros((img_size, img_size), dtype=np.uint8)
    cx         = np.random.randint(img_size//3, 2*img_size//3)
    cy         = np.random.randint(img_size//3, 2*img_size//3)
    base_angle = np.random.uniform(0, 180)
    n_directions  = np.random.randint(4, 8)
    streak_width  = np.random.randint(3, 6)

    for i in range(n_directions):
        theta = np.radians(base_angle + i * (180 / n_directions))
        dx    = np.cos(theta)
        dy    = np.sin(theta)

        # Draw streak in both directions from center point
        for direction in [1, -1]:
            x1 = int(cx + direction * dx * img_size)
            y1 = int(cy + direction * dy * img_size)
            cv2.line(mask, (cx, cy), (x1, y1), 255, streak_width)

    # Central metal object
    r = np.random.randint(8, 16)
    cv2.circle(mask, (cx, cy), r, 255, -1)

    mask = binary_dilation(
        mask > 0, iterations=4
    ).astype(np.uint8) * 255

    return mask


# ══════════════════════════════════════════════════════════════════════════
#  MASK GENERATOR 4 — Expanded (NEW)
# ══════════════════════════════════════════════════════════════════════════

def generate_expanded_mask(img_size=256):
    """
    Large base shape with aggressive dilation margin.
    Mask coverage: ~25–45%
    Clinically represents: large orthopedic plates, dense bilateral
    hardware, or hip prosthesis stems where severe beam hardening
    extends the corrupted zone well beyond the implant boundary itself.
    """
    mask  = np.zeros((img_size, img_size), dtype=np.uint8)
    shape = np.random.choice(["large_plate", "large_rod", "large_oval"])
    cx    = np.random.randint(img_size//3, 2*img_size//3)
    cy    = np.random.randint(img_size//3, 2*img_size//3)

    if shape == "large_plate":
        w     = np.random.randint(50, 90)
        h     = np.random.randint(10, 20)
        angle = np.random.uniform(-30, 30)
        pts   = cv2.boxPoints((
            (float(cx), float(cy)),
            (float(w),  float(h)),
            float(angle)
        ))
        pts = np.clip(pts.astype(np.int32), 0, img_size - 1)
        cv2.fillPoly(mask, [pts], 255)

    elif shape == "large_rod":
        length = np.random.randint(80, 130)
        thick  = np.random.randint(8, 14)
        angle  = np.random.uniform(-45, 45)
        x1 = int(cx + length/2 * np.cos(np.radians(angle)))
        y1 = int(cy + length/2 * np.sin(np.radians(angle)))
        x2 = int(cx - length/2 * np.cos(np.radians(angle)))
        y2 = int(cy - length/2 * np.sin(np.radians(angle)))
        x1, y1 = np.clip(x1, 0, img_size-1), np.clip(y1, 0, img_size-1)
        x2, y2 = np.clip(x2, 0, img_size-1), np.clip(y2, 0, img_size-1)
        cv2.line(mask, (x1, y1), (x2, y2), 255, thick)

    elif shape == "large_oval":
        rx = np.random.randint(25, 45)
        ry = np.random.randint(35, 55)
        cv2.ellipse(
            mask, (cx, cy), (rx, ry),
            np.random.uniform(0, 180), 0, 360, 255, -1
        )

    # Aggressive dilation — extended artifact zone
    mask = binary_dilation(
        mask > 0, iterations=10
    ).astype(np.uint8) * 255

    return mask


# ══════════════════════════════════════════════════════════════════════════
#  ARTIFACT INSERTER — used by all mask types
# ══════════════════════════════════════════════════════════════════════════

def insert_metal(clean_img, metal_shape):
    """
    Insert the metal object into the clean image.
    Metal pixels become saturated white (255).
    Add a small halo of bright pixels around the metal (beam hardening).
    This function is only called for the standard mask type which
    produces a separate metal_shape canvas.
    For the three new mask types the mask itself is used directly.
    """
    img = clean_img.copy().astype(np.float32)

    halo = binary_dilation(
        (metal_shape > 0).astype(np.uint8), iterations=3
    ).astype(np.float32)
    img = img + halo * 40

    img[metal_shape > 0] = 255

    return np.clip(img, 0, 255).astype(np.uint8)


def insert_metal_from_mask(clean_img, mask):
    """
    For the three new mask types, create an artifact image directly
    from the mask — mark the masked region as saturated white.
    Simpler than the standard pipeline because the mask already
    encodes the full artifact region shape.
    """
    img = clean_img.copy().astype(np.float32)
    img[mask > 0] = 255
    return np.clip(img, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════
#  FIND LUNG-LEVEL SLICES
# ══════════════════════════════════════════════════════════════════════════

print("Finding suitable lung slices...")
all_files  = sorted([f for f in os.listdir(CLEAN_DIR) if f.endswith(".png")])
lung_files = []

for f in all_files:
    img = np.array(Image.open(os.path.join(CLEAN_DIR, f)))
    if (img < 50).sum() / img.size > 0.25:
        lung_files.append(f)
    if len(lung_files) >= NUM_CASES * 3:   # collect extra for skipped cases
        break

print(f"Found {len(lung_files)} lung slices.\n")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN GENERATION LOOP
# ══════════════════════════════════════════════════════════════════════════

# How often each mask type appears — must sum to 1.0
mask_type_weights = {
    "standard":          0.40,   # 40% — small screw/rod/plate
    "wide":              0.25,   # 25% — bilateral large hardware
    "alternating_lines": 0.20,   # 20% — streak pattern
    "expanded":          0.15,   # 15% — large plate/rod with big dilation
}

mask_types = list(mask_type_weights.keys())
weights    = list(mask_type_weights.values())

print(f"Generating {NUM_CASES} cases with 4 mask types...\n")
print(f"  standard (40%)          — small screw / rod / plate")
print(f"  wide (25%)              — bilateral large hardware")
print(f"  alternating_lines (20%) — beam hardening streaks")
print(f"  expanded (15%)          — large plate / rod with big dilation\n")

generated   = 0
type_counts = {t: 0 for t in mask_types}
pbar        = tqdm(total=NUM_CASES)

for idx in range(NUM_CASES * 5):      # extra iterations to handle skipped cases
    if generated >= NUM_CASES:
        break

    fname = lung_files[idx % len(lung_files)]
    clean = np.array(Image.open(os.path.join(CLEAN_DIR, fname)))

    # Pick mask type randomly according to weights
    mask_type = np.random.choice(mask_types, p=weights)

    # ── Generate mask and artifact based on type ──────────────────────────

    if mask_type == "standard":
        # Original pipeline: separate metal shape canvas + insert_metal()
        metal_shape, mask = create_metal_and_mask(img_size=IMG_SIZE)
        artifact = insert_metal(clean, metal_shape)

    elif mask_type == "wide":
        mask     = generate_wide_mask(img_size=IMG_SIZE)
        artifact = insert_metal_from_mask(clean, mask)

    elif mask_type == "alternating_lines":
        mask     = generate_alternating_lines_mask(img_size=IMG_SIZE)
        artifact = insert_metal_from_mask(clean, mask)

    elif mask_type == "expanded":
        mask     = generate_expanded_mask(img_size=IMG_SIZE)
        artifact = insert_metal_from_mask(clean, mask)

    # ── Coverage filter ───────────────────────────────────────────────────
    coverage = (mask > 0).sum() / (IMG_SIZE * IMG_SIZE)

    # Skip if mask is too small or unrealistically large
    if coverage < 0.02 or coverage > 0.50:
        continue

    # ── Save the triplet ──────────────────────────────────────────────────
    base = f"case_{generated:04d}_{mask_type}.png"

    Image.fromarray(artifact).save(os.path.join(OUTPUT_DIR, "artifact", base))
    Image.fromarray(clean).save(   os.path.join(OUTPUT_DIR, "clean",    base))
    Image.fromarray(mask).save(    os.path.join(OUTPUT_DIR, "mask",     base))

    type_counts[mask_type] += 1
    generated += 1
    pbar.update(1)

    print(f"  case_{generated-1:04d} [{mask_type:18s}] | "
          f"{fname[:40]} | coverage: {coverage*100:.1f}%")

pbar.close()

# ── Final summary ─────────────────────────────────────────────────────────
print(f"\nDone. Generated {generated} cases.")
print(f"Output: {OUTPUT_DIR}\n")

print("Breakdown by mask type:")
for t, count in type_counts.items():
    pct = count / generated * 100 if generated > 0 else 0
    print(f"  {t:22s}: {count:4d} cases  ({pct:.1f}%)")

# Coverage statistics
all_masks  = os.listdir(os.path.join(OUTPUT_DIR, "mask"))
coverages  = []
for mf in all_masks:
    m = np.array(Image.open(os.path.join(OUTPUT_DIR, "mask", mf)))
    coverages.append((m > 0).sum() / (IMG_SIZE * IMG_SIZE) * 100)

print(f"\nMask coverage statistics:")
print(f"  Mean : {np.mean(coverages):.1f}%")
print(f"  Min  : {np.min(coverages):.1f}%")
print(f"  Max  : {np.max(coverages):.1f}%")
print(f"  Std  : {np.std(coverages):.1f}%")