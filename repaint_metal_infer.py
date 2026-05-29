# repaint_metal_infer.py
# RePaint inference for metal artifact removal

import sys
import os
import numpy as np
import torch as th
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, r"D:\project\RePaint")
sys.path.insert(0, r"D:\project\guided-diffusion")

# ── CONFIGURATION ──────────────────────────────────────────────
CHECKPOINT  = r"D:\project\checkpoints\ema_0.9999_500000.pt"
GT_DIR      = r"D:\project\metal_artifact_test\artifact"
MASK_DIR    = r"D:\project\metal_artifact_test\mask"
CLEAN_DIR   = r"D:\project\metal_artifact_test\clean"  # ground truth for evaluation
OUTPUT_DIR  = r"D:\project\RePaint\log\metal_artifacts"
IMAGE_SIZE  = 256
DEVICE      = "cuda" if th.cuda.is_available() else "cpu"

# Larger jump_n_sample than nodule inpainting
# because metal artifact masks are bigger
T             = 1000
JUMP_LENGTH   = 10
JUMP_N_SAMPLE = 10
# ───────────────────────────────────────────────────────────────

os.makedirs(os.path.join(OUTPUT_DIR, "inpainted"),   exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "comparison"),  exist_ok=True)

from guided_diffusion.script_util import create_model_and_diffusion

model_config = dict(
    image_size              = IMAGE_SIZE,
    num_channels            = 192,
    num_res_blocks          = 3,
    num_heads               = 4,
    num_head_channels       = 64,
    num_heads_upsample      = -1,
    channel_mult            = "",
    attention_resolutions   = "32,16,8",
    learn_sigma             = True,
    resblock_updown         = True,
    use_scale_shift_norm    = True,
    use_fp16                = True,
    use_new_attention_order = True,
    use_checkpoint          = False,
    dropout                 = 0.0,
    class_cond              = False,
    diffusion_steps         = 1000,
    noise_schedule          = "cosine",
    rescale_learned_sigmas  = False,
    rescale_timesteps       = False,
    use_kl                  = False,
    predict_xstart          = False,
    timestep_respacing      = str(T),
)

print(f"Loading model: {CHECKPOINT}")
model, diffusion = create_model_and_diffusion(**model_config)
state = th.load(CHECKPOINT, map_location="cpu")
model.load_state_dict(state)
model.to(DEVICE)
model.convert_to_fp16()
model.eval()
print("Model loaded.\n")

def normalize_inpainted_region(inpainted, original, mask):
    """
    Adjust the brightness of the inpainted region to match
    the surrounding tissue intensity. Reduces white blob artifacts.
    """
    inp_np  = inpainted.squeeze().cpu().numpy()
    orig_np = original.squeeze().cpu().numpy()
    mask_np = mask.squeeze().cpu().numpy()

    # Get surrounding tissue pixels (unmasked region, excluding background)
    surround = orig_np[(mask_np < 0.5) & (orig_np > -0.8)]
    inpaint_region = inp_np[mask_np > 0.5]

    if len(surround) > 100 and len(inpaint_region) > 10:
        # Match mean intensity of inpainted region to surrounding
        surround_mean = surround.mean()
        inpaint_mean  = inpaint_region.mean()
        shift = surround_mean - inpaint_mean

        # Apply shift only within the masked region
        corrected = inp_np.copy()
        corrected[mask_np > 0.5] = np.clip(
            inp_np[mask_np > 0.5] + shift * 0.5,
            -1.0, 1.0
        )

        # Convert back to tensor
        corrected_t = th.from_numpy(corrected).unsqueeze(0).unsqueeze(0)
        return corrected_t

    return inpainted


def build_schedule(T, jump_length, jump_n_sample):
    jumps = {}
    for j in range(0, T - jump_length, jump_length):
        jumps[j] = jump_n_sample - 1
    t = T
    ts = []
    while t >= 1:
        t -= 1
        ts.append(t)
        if jumps.get(t, 0) > 0:
            jumps[t] -= 1
            for _ in range(jump_length):
                t += 1
                ts.append(t)
    return ts


def load_image_and_mask(fname):
    img  = np.array(Image.open(os.path.join(GT_DIR,   fname)).convert("L"))
    mask = np.array(Image.open(os.path.join(MASK_DIR, fname)).convert("L"))
    img_t  = th.from_numpy(img).float() / 127.5 - 1.0
    img_t  = img_t.unsqueeze(0).unsqueeze(0).to(DEVICE)
    mask_t = th.from_numpy(mask).float() / 255.0
    mask_t = mask_t.unsqueeze(0).unsqueeze(0).to(DEVICE)
    return img_t, mask_t


def repaint_infer(model, diffusion, gt, mask, schedule):
    with th.no_grad():
        x = th.randn_like(gt)
        for t_val in tqdm(schedule, desc="  Denoising", leave=False):
            t_batch  = th.tensor([t_val], device=DEVICE)
            noise    = th.randn_like(gt)
            gt_noisy = diffusion.q_sample(gt, t_batch, noise=noise)
            out      = diffusion.p_sample(
                model, x, t_batch,
                clip_denoised=True,
                model_kwargs={},
            )
            x_prev = out["sample"]
            x = gt_noisy * (1 - mask) + x_prev * mask
    return x


def save_comparison(fname, artifact, clean_gt, mask, inpainted):
    """
    Save 4-panel comparison:
    artifact | mask overlay | inpainted | clean ground truth
    """
    def to_np(t):
        return ((t.squeeze().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)

    art_np  = to_np(artifact)
    inp_np  = to_np(inpainted)
    mask_np = (mask.squeeze().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    # Red overlay on artifact
    art_rgb = np.stack([art_np]*3, axis=-1)
    art_rgb[mask_np > 127] = [255, 50, 50]

    panels = [np.stack([art_np]*3, axis=-1), art_rgb,
              np.stack([inp_np]*3, axis=-1)]

    # Add clean ground truth panel if available
    clean_path = os.path.join(CLEAN_DIR, fname)
    if os.path.exists(clean_path):
        clean_np = np.array(Image.open(clean_path).convert("L"))
        panels.append(np.stack([clean_np]*3, axis=-1))

    panel = np.concatenate(panels, axis=1)
    Image.fromarray(panel).save(os.path.join(OUTPUT_DIR, "comparison", fname))
    Image.fromarray(inp_np).save(os.path.join(OUTPUT_DIR, "inpainted",  fname))


schedule = build_schedule(T, JUMP_LENGTH, JUMP_N_SAMPLE)
fnames   = sorted([f for f in os.listdir(GT_DIR) if f.endswith(".png")])

print(f"Processing {len(fnames)} metal artifact cases...\n")

for idx, fname in enumerate(fnames):
    print(f"[{idx+1}/{len(fnames)}] {fname}")
    gt, mask = load_image_and_mask(fname)
    inpainted = repaint_infer(model, diffusion, gt, mask, schedule)
    inpainted = normalize_inpainted_region(inpainted, gt, mask)

    # Load artifact tensor for comparison panel
    art_np  = np.array(Image.open(os.path.join(GT_DIR, fname)).convert("L"))
    art_t   = th.from_numpy(art_np).float() / 127.5 - 1.0
    art_t   = art_t.unsqueeze(0).unsqueeze(0)

    save_comparison(fname, art_t, None, mask, inpainted)

print(f"\nDone. Results in: {OUTPUT_DIR}")
