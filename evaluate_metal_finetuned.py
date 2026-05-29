# evaluate_metal_finetuned.py
import os, numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

CLEAN_DIR      = r"D:/project/metal_artifact_test/clean"
MASK_DIR       = r"D:/project/metal_artifact_test/mask"
REPAINT_DIR    = r"D:/project/RePaint/log/metal_artifacts/inpainted"
FINETUNED_DIR  = r"D:/project/results/metal_finetuned/inpainted"

def evaluate(inpainted_dir, label):
    ssim_full, psnr_full, ssim_mask = [], [], []
    for fname in sorted(os.listdir(inpainted_dir)):
        if not fname.endswith(".png"):
            continue
        clean_p = os.path.join(CLEAN_DIR, fname)
        if not os.path.exists(clean_p):
            continue
        clean = np.array(Image.open(clean_p)).astype(np.float32)
        inp   = np.array(Image.open(os.path.join(inpainted_dir, fname))).astype(np.float32)
        mask  = np.array(Image.open(os.path.join(MASK_DIR, fname)))
        ssim_full.append(ssim(clean, inp, data_range=255))
        psnr_full.append(psnr(clean, inp, data_range=255))
        m = mask > 127
        if m.sum() > 200:
            rows, cols = np.where(m)
            r1,r2 = rows.min(),rows.max()
            c1,c2 = cols.min(),cols.max()
            if r2-r1>=7 and c2-c1>=7:
                ssim_mask.append(ssim(
                    clean[r1:r2,c1:c2], inp[r1:r2,c1:c2], data_range=255
                ))
    print(f"\n{label}")
    print(f"  SSIM full   : {np.mean(ssim_full):.4f}")
    print(f"  PSNR full   : {np.mean(psnr_full):.2f} dB")
    print(f"  SSIM masked : {np.mean(ssim_mask):.4f}")

evaluate(REPAINT_DIR,   "RePaint baseline")
evaluate(FINETUNED_DIR, "Fine-tuned metal model")