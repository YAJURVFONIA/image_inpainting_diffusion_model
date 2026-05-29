# check_finetune_data.py
# Verify that nodule mask pairs exist and look correct before fine-tuning

import os
import numpy as np
from PIL import Image
from tqdm import tqdm

IMG_DIR  = r"D:/project/processed/train/images"
MASK_DIR = r"D:/project/processed/train/masks"

print("Scanning for nodule mask pairs...")
nodule_pairs = []
for fname in tqdm(os.listdir(MASK_DIR)):
    if not fname.endswith(".png"):
        continue
    mask = np.array(Image.open(os.path.join(MASK_DIR, fname)))
    if mask.max() > 0:
        img_path = os.path.join(IMG_DIR, fname)
        if os.path.exists(img_path):
            nodule_pairs.append(fname)

print(f"\nNodule mask pairs found : {len(nodule_pairs)}")
print(f"Total training images   : {len(os.listdir(IMG_DIR))}")

# Check one example visually
if nodule_pairs:
    fname = nodule_pairs[0]
    img  = np.array(Image.open(os.path.join(IMG_DIR,  fname)))
    mask = np.array(Image.open(os.path.join(MASK_DIR, fname)))

    print(f"\nExample pair  : {fname}")
    print(f"Image shape   : {img.shape}  range [{img.min()}, {img.max()}]")
    print(f"Mask shape    : {mask.shape}  unique values: {np.unique(mask)}")
    print(f"Mask coverage : {(mask>0).sum()/(256*256)*100:.1f}% of image")

    # Save visual check
    overlay = np.stack([img, img, img], axis=-1)
    overlay[mask > 0] = [255, 50, 50]
    Image.fromarray(overlay.astype(np.uint8)).save(
        r"D:/project/finetune_data_check.png"
    )
    print(f"\nSaved overlay to D:/project/finetune_data_check.png")
    print("Open it to confirm image/mask alignment is correct.")