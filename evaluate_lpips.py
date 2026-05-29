# evaluate_lpips.py
# Compute LPIPS (Learned Perceptual Image Patch Similarity) score
# for lung CT inpainting results
#
# LPIPS measures perceptual similarity between inpainted and ground truth images.
# Lower score = more perceptually similar = better inpainting quality.
#
# Usage:
#   python evaluate_lpips.py
#
# Install dependency first:
#   pip install lpips

import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# ── Install lpips if not present ──────────────────────────────────────────
try:
    import lpips
except ImportError:
    import subprocess, sys
    print("Installing lpips...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "lpips"])
    import lpips

# ── CONFIGURATION — edit these paths ──────────────────────────────────────

# Ground truth clean images (original CT slices without nodule)
GT_DIR = r"D:\project\metal_artifact_test\clean"

# Inpainted images — point to whichever method you want to evaluate
# Option A: RePaint baseline results
INPAINTED_DIR = r"D:\project\results\metal_finetuned\inpainted"

# Option B: Fine-tuned model results (uncomment to use)
# INPAINTED_DIR = r"D:/project/RePaint/log/finetuned_inpaint/inpainted"

# Option C: Metal artifact fine-tuned results (uncomment to use)
# INPAINTED_DIR = r"D:/project/results/metal_finetuned/inpainted"

# Mask directory — used to compute masked-region LPIPS separately
MASK_DIR = r"D:\project\metal_artifact_test\mask"

# Which LPIPS backbone to use: 'alex' (fastest), 'vgg' (standard), 'squeeze'
# 'alex' is recommended for evaluation benchmarks
LPIPS_NET = "alex"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────────────────────────────────────────────────────────


def load_as_rgb_tensor(path, device):
    """
    Load a grayscale PNG and convert to an RGB tensor in [-1, 1] range.

    LPIPS expects:
    - Shape: (1, 3, H, W)
    - Range: [-1, 1]
    - RGB format (3 channels)

    Since CT images are grayscale, we duplicate the single channel
    into all 3 RGB channels. This is standard practice for computing
    LPIPS on grayscale medical images.
    """
    img = np.array(Image.open(path).convert("L")).astype(np.float32)

    # Normalize [0, 255] → [-1, 1]
    img = img / 127.5 - 1.0

    # Shape: (H, W) → (1, 1, H, W)
    img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)

    # Repeat single channel → 3 channels: (1, 1, H, W) → (1, 3, H, W)
    img_t = img_t.repeat(1, 3, 1, 1)

    return img_t.to(device)


def load_mask(path):
    """Load binary mask as numpy array."""
    return np.array(Image.open(path).convert("L"))


def crop_to_mask(tensor, mask_np, padding=10):
    """
    Crop tensor to the bounding box of the mask region with padding.
    Returns cropped tensor and whether the mask was large enough.
    """
    rows, cols = np.where(mask_np > 127)
    if len(rows) < 100:
        return None, False

    r1 = max(0, rows.min() - padding)
    r2 = min(tensor.shape[2], rows.max() + padding)
    c1 = max(0, cols.min() - padding)
    c2 = min(tensor.shape[3], cols.max() + padding)

    # LPIPS requires minimum spatial size
    if (r2 - r1) < 16 or (c2 - c1) < 16:
        return None, False

    return tensor[:, :, r1:r2, c1:c2], True


def main():
    print("=" * 60)
    print("  LPIPS Evaluation for Lung CT Inpainting")
    print("=" * 60)
    print(f"\n  Ground truth dir : {GT_DIR}")
    print(f"  Inpainted dir    : {INPAINTED_DIR}")
    print(f"  LPIPS backbone   : {LPIPS_NET}")
    print(f"  Device           : {DEVICE}\n")

    # Check directories exist
    for d, name in [(GT_DIR, "GT_DIR"), (INPAINTED_DIR, "INPAINTED_DIR")]:
        if not os.path.exists(d):
            raise FileNotFoundError(
                f"{name} not found: {d}\n"
                f"Please update the path in the CONFIGURATION section."
            )

    # Load LPIPS model
    print("Loading LPIPS model...")
    loss_fn = lpips.LPIPS(net=LPIPS_NET).to(DEVICE)
    loss_fn.eval()
    print("LPIPS model ready.\n")

    # Collect files
    gt_files = sorted([f for f in os.listdir(GT_DIR) if f.endswith(".png")])
    matched  = []
    for fname in gt_files:
        inp_path = os.path.join(INPAINTED_DIR, fname)
        if os.path.exists(inp_path):
            matched.append(fname)

    print(f"Found {len(matched)} matched image pairs.\n")
    if len(matched) == 0:
        print("ERROR: No matching files found between GT and inpainted directories.")
        print("Make sure filenames match exactly between the two folders.")
        return

    # ── Compute LPIPS ────────────────────────────────────────────────────

    lpips_full   = []   # full image LPIPS
    lpips_masked = []   # masked region LPIPS (only where mask > 0)
    mask_found   = 0

    with torch.no_grad():
        for fname in tqdm(matched, desc="Computing LPIPS"):

            gt_path  = os.path.join(GT_DIR,       fname)
            inp_path = os.path.join(INPAINTED_DIR, fname)

            # Load both images as RGB tensors in [-1, 1]
            gt_t  = load_as_rgb_tensor(gt_path,  DEVICE)
            inp_t = load_as_rgb_tensor(inp_path, DEVICE)

            # ── Full image LPIPS ──────────────────────────────────────
            score_full = loss_fn(gt_t, inp_t).item()
            lpips_full.append(score_full)

            # ── Masked region LPIPS ───────────────────────────────────
            mask_path = os.path.join(MASK_DIR, fname)
            if os.path.exists(mask_path):
                mask_np = load_mask(mask_path)

                if mask_np.max() > 0:
                    gt_crop,  ok1 = crop_to_mask(gt_t,  mask_np)
                    inp_crop, ok2 = crop_to_mask(inp_t, mask_np)

                    if ok1 and ok2:
                        score_masked = loss_fn(gt_crop, inp_crop).item()
                        lpips_masked.append(score_masked)
                        mask_found += 1

    # ── Results ──────────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print("  LPIPS Results")
    print("=" * 60)
    print(f"\n  Method            : {os.path.basename(INPAINTED_DIR)}")
    print(f"  LPIPS backbone    : {LPIPS_NET}")
    print(f"  Images evaluated  : {len(lpips_full)}")
    print(f"\n  Full image LPIPS  : {np.mean(lpips_full):.4f}  "
          f"± {np.std(lpips_full):.4f}")
    print(f"  (lower is better; 0.0 = identical, 1.0 = completely different)\n")

    if lpips_masked:
        print(f"  Masked region LPIPS : {np.mean(lpips_masked):.4f}  "
              f"± {np.std(lpips_masked):.4f}")
        print(f"  (computed over {mask_found} slices with nodule masks)")
        print(f"  (this is the primary quality metric for inpainting)\n")
    else:
        print("  Masked region LPIPS : N/A (no mask files found in MASK_DIR)")
        print(f"  MASK_DIR checked    : {MASK_DIR}\n")

    # ── Interpretation ────────────────────────────────────────────────────
    mean_full = np.mean(lpips_full)
    print("  Interpretation:")
    if mean_full < 0.05:
        print("  Full image: Excellent — perceptually very similar to ground truth.")
    elif mean_full < 0.10:
        print("  Full image: Good — minor perceptual differences.")
    elif mean_full < 0.20:
        print("  Full image: Fair — noticeable perceptual differences.")
    else:
        print("  Full image: Poor — significant perceptual differences.")

    if lpips_masked:
        mean_masked = np.mean(lpips_masked)
        print(f"\n  Masked region score {mean_masked:.4f}:")
        if mean_masked < 0.10:
            print("  Excellent inpainting — generated region is perceptually close to real anatomy.")
        elif mean_masked < 0.20:
            print("  Good inpainting — some perceptual difference in the inpainted region.")
        elif mean_masked < 0.35:
            print("  Fair inpainting — visible perceptual difference; consider more training steps.")
        else:
            print("  Poor inpainting — large perceptual gap; model needs improvement.")

    print("\n" + "=" * 60)

    # ── Per-image breakdown (top 5 worst and best) ────────────────────────
    if len(lpips_full) >= 5:
        paired = list(zip(lpips_full, matched))
        paired.sort(key=lambda x: x[0])

        print("\n  5 Best inpainted images (lowest LPIPS):")
        for score, fname in paired[:5]:
            print(f"    {fname:<50s}  LPIPS = {score:.4f}")

        print("\n  5 Worst inpainted images (highest LPIPS):")
        for score, fname in paired[-5:]:
            print(f"    {fname:<50s}  LPIPS = {score:.4f}")

    print()


if __name__ == "__main__":
    main()
