import os
import numpy as np
from PIL import Image

mask_dir = r"D:/project/processed/train/masks"
files = os.listdir(mask_dir)

with_nodule = []
for f in files:
    mask = np.array(Image.open(os.path.join(mask_dir, f)))
    if mask.max() > 0:
        with_nodule.append(f)

print(f"Total mask files      : {len(files)}")
print(f"Masks with nodule     : {len(with_nodule)}")
print(f"Blank masks (correct) : {len(files) - len(with_nodule)}")
print(f"Example nodule mask   : {with_nodule[0] if with_nodule else 'none found'}")