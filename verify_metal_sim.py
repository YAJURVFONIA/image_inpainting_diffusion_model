# verify_metal_sim.py
import os
import numpy as np
from PIL import Image
import random

ART_DIR   = r"D:/project/metal_finetune_data/artifact"
CLEAN_DIR = r"D:/project/metal_finetune_data/clean"
MASK_DIR  = r"D:/project/metal_finetune_data/mask"

files = sorted(os.listdir(ART_DIR))
samples = random.sample(files, min(5, len(files)))

for fname in samples:
    art   = np.array(Image.open(os.path.join(ART_DIR,   fname)))
    clean = np.array(Image.open(os.path.join(CLEAN_DIR, fname)))
    mask  = np.array(Image.open(os.path.join(MASK_DIR,  fname)))

    # Red overlay on artifact showing mask region
    overlay = np.stack([art, art, art], axis=-1)
    overlay[mask > 0] = [255, 50, 50]

    # 4-panel: artifact | mask overlay | clean | difference
    diff = np.abs(art.astype(int) - clean.astype(int)).clip(0,255).astype(np.uint8)
    panel = np.concatenate([
        np.stack([art]*3,   axis=-1),
        overlay,
        np.stack([clean]*3, axis=-1),
        np.stack([diff]*3,  axis=-1),
    ], axis=1)

    out_name = fname.replace(".png", "_check.png")
    Image.fromarray(panel.astype(np.uint8)).save(
        os.path.join(r"D:/project", out_name)
    )
    coverage = (mask > 0).sum() / (256*256) * 100
    print(f"{fname}: mask coverage {coverage:.1f}%")

print("\nSaved 5 verification images to D:/project/")
print("Open them to check: artifact | mask overlay | clean | difference")