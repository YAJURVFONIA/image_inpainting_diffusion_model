# # evaluate_metal.py
# import os
# import numpy as np
# from PIL import Image
# from skimage.metrics import structural_similarity as ssim
# from skimage.metrics import peak_signal_noise_ratio as psnr
# from tqdm import tqdm

# CLEAN_DIR     = r"C:\Users\Yajurv\Desktop\New folder\metal_artifact_test\clean"
# INPAINTED_DIR = r"C:\Users\Yajurv\Desktop\metal_artifacts4\inpainted"
# MASK_DIR      = r"C:\Users\Yajurv\Desktop\New folder\metal_artifact_test\mask"

# ssim_scores, psnr_scores, ssim_masked = [], [], []

# for fname in tqdm(os.listdir(INPAINTED_DIR)):
#     if not fname.endswith(".png"):
#         continue
#     clean_path = os.path.join(CLEAN_DIR, fname)
#     if not os.path.exists(clean_path):
#         continue

#     clean = np.array(Image.open(clean_path)).astype(np.float32)
#     inp   = np.array(Image.open(os.path.join(INPAINTED_DIR, fname))).astype(np.float32)
#     mask  = np.array(Image.open(os.path.join(MASK_DIR, fname)))

#     ssim_scores.append(ssim(clean, inp, data_range=255))
#     psnr_scores.append(psnr(clean, inp, data_range=255))

#     # SSIM within the masked region only
#     m = mask > 127
#     if m.sum() > 200:
#         rows, cols = np.where(m)
#         r1,r2 = rows.min(), rows.max()
#         c1,c2 = cols.min(), cols.max()
#         if r2-r1 >= 7 and c2-c1 >= 7:
#             ssim_masked.append(ssim(
#                 clean[r1:r2, c1:c2],
#                 inp[r1:r2, c1:c2],
#                 data_range=255
#             ))

# print(f"\n=== Metal Artifact Removal Results ===")
# print(f"Cases evaluated     : {len(ssim_scores)}")
# print(f"SSIM (full image)   : {np.mean(ssim_scores):.4f}")
# print(f"PSNR (full image)   : {np.mean(psnr_scores):.2f} dB")
# print(f"SSIM (masked region): {np.mean(ssim_masked):.4f}")






# evaluate_metal.py
import os
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from tqdm import tqdm

CLEAN_DIR     = r"D:\project\metal_artifact_test\clean"
INPAINTED_DIR = r"D:\project\results\metal_finetuned\inpainted"
MASK_DIR      = r"D:\project\metal_artifact_test\mask"

# Added psnr_masked list here
ssim_scores, psnr_scores, ssim_masked, psnr_masked = [], [], [], []

for fname in tqdm(os.listdir(INPAINTED_DIR)):
    if not fname.endswith(".png"):
        continue
    clean_path = os.path.join(CLEAN_DIR, fname)
    if not os.path.exists(clean_path):
        continue

    clean = np.array(Image.open(clean_path)).astype(np.float32)
    inp   = np.array(Image.open(os.path.join(INPAINTED_DIR, fname))).astype(np.float32)
    mask  = np.array(Image.open(os.path.join(MASK_DIR, fname)))

    ssim_scores.append(ssim(clean, inp, data_range=255))
    psnr_scores.append(psnr(clean, inp, data_range=255))

    # SSIM and PSNR within the masked region only
    m = mask > 127
    if m.sum() > 200:
        rows, cols = np.where(m)
        r1, r2 = rows.min(), rows.max()
        c1, c2 = cols.min(), cols.max()
        
        # SSIM requires a minimum window size (default 7x7)
        if r2-r1 >= 7 and c2-c1 >= 7:
            clean_crop = clean[r1:r2, c1:c2]
            inp_crop   = inp[r1:r2, c1:c2]
            
            ssim_masked.append(ssim(clean_crop, inp_crop, data_range=255))
            
            # --- CALCULATE MASKED PSNR HERE ---
            psnr_masked.append(psnr(clean_crop, inp_crop, data_range=255))

print(f"\n=== Metal Artifact Removal Results ===")
print(f"Cases evaluated      : {len(ssim_scores)}")
print(f"SSIM (full image)    : {np.mean(ssim_scores):.4f}")
print(f"PSNR (full image)    : {np.mean(psnr_scores):.2f} dB")
print("-" * 38)
print(f"SSIM (masked region) : {np.mean(ssim_masked):.4f}")
print(f"PSNR (masked region) : {np.mean(psnr_masked):.2f} dB") # New print line