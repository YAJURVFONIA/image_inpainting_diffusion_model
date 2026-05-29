# repaint_finetuned_infer.py
# Inference using the fine-tuned inpainting model
# Much simpler than RePaint — no resampling loops needed

import sys
import os
import numpy as np
import torch as th
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, r"D:\project\RePaint")
sys.path.insert(0, r"D:\project\guided-diffusion")

# ── CONFIGURATION ──────────────────────────────────────────────────
CHECKPOINT  = r"D:\project\checkpoints\inpaint_finetune\inpaint_ft_final.pt"
GT_DIR      = r"D:\project\RePaint\data\lung_ct\gt"
MASK_DIR    = r"D:\project\RePaint\data\lung_ct\mask"
OUTPUT_DIR  = r"D:\project\RePaint\log\finetuned_inpaint"
IMAGE_SIZE  = 256
DEVICE      = "cuda" if th.cuda.is_available() else "cpu"
T           = 250    # denoising steps
# ───────────────────────────────────────────────────────────────────

os.makedirs(os.path.join(OUTPUT_DIR, "inpainted"),  exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "comparison"), exist_ok=True)

from guided_diffusion.script_util import create_model_and_diffusion
import torch.nn as nn

# Must match training config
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
    use_fp16                = False,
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

print("Building model architecture...")
model, diffusion = create_model_and_diffusion(**model_config)

# Apply the same 1→3 channel modification
old_conv = model.input_blocks[0][0]
new_conv = nn.Conv2d(
    in_channels  = 3,
    out_channels = old_conv.out_channels,
    kernel_size  = old_conv.kernel_size,
    stride       = old_conv.stride,
    padding      = old_conv.padding,
)
model.input_blocks[0][0] = new_conv

print(f"Loading fine-tuned checkpoint: {CHECKPOINT}")
state = th.load(CHECKPOINT, map_location="cpu")
model.load_state_dict(state)
model.to(DEVICE)
model.eval()
print("Model ready.\n")


def inpaint(model, diffusion, gt, mask):
    """
    Direct inpainting with fine-tuned model.
    No resampling loops — one clean pass through the denoising chain.

    At each step:
    1. Build 3-channel input: [noisy_x, mask, masked_gt]
    2. Model predicts the denoised image
    3. Replace known pixels with noisy versions of real image
    4. Repeat until t=0
    """
    masked_gt = gt * (1.0 - mask)

    with th.no_grad():
        # Start from pure Gaussian noise
        x = th.randn_like(gt)

        for t_val in tqdm(range(T-1, -1, -1),
                          desc="  Denoising", leave=False):
            t_batch = th.tensor([t_val], device=DEVICE)

            # 3-channel input for fine-tuned model
            model_input = th.cat([x, mask, masked_gt], dim=1)

            # One denoising step
            out    = diffusion.p_sample(
                model,
                model_input,
                t_batch,
                clip_denoised=True,
                model_kwargs={},
            )
            x_prev = out["sample"]

            # Keep known pixels consistent with real image
            if t_val > 0:
                noise    = th.randn_like(gt)
                gt_noisy = diffusion.q_sample(gt, t_batch, noise=noise)
                x = gt_noisy * (1 - mask) + x_prev * mask
            else:
                # At t=0, use model output directly for the masked region
                x = gt * (1 - mask) + x_prev * mask

    return x


def save_comparison(fname, original, mask, inpainted):
    def to_np(t):
        return ((t.squeeze().cpu().numpy() + 1) * 127.5).clip(0,255).astype(np.uint8)

    orig_np = to_np(original)
    inp_np  = to_np(inpainted)
    mask_np = (mask.squeeze().cpu().numpy() * 255).clip(0,255).astype(np.uint8)

    overlay = np.stack([orig_np]*3, axis=-1)
    overlay[mask_np > 127] = [255, 50, 50]

    panel = np.concatenate([
        np.stack([orig_np]*3, axis=-1),
        overlay,
        np.stack([inp_np]*3, axis=-1),
    ], axis=1)

    Image.fromarray(panel).save(os.path.join(OUTPUT_DIR, "comparison", fname))
    Image.fromarray(inp_np).save(os.path.join(OUTPUT_DIR, "inpainted",  fname))


# ── Main inference loop ──────────────────────────────────────────────

fnames = sorted([f for f in os.listdir(GT_DIR) if f.endswith(".png")])
print(f"Processing {len(fnames)} images...\n")

for idx, fname in enumerate(fnames):
    print(f"[{idx+1}/{len(fnames)}] {fname}")

    gt   = np.array(Image.open(os.path.join(GT_DIR,   fname)).convert("L"))
    mask = np.array(Image.open(os.path.join(MASK_DIR, fname)).convert("L"))

    gt_t   = th.from_numpy(gt.astype(np.float32) / 127.5 - 1).unsqueeze(0).unsqueeze(0).to(DEVICE)
    mask_t = th.from_numpy(mask.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)

    inpainted = inpaint(model, diffusion, gt_t, mask_t)
    save_comparison(fname, gt_t, mask_t, inpainted)

print(f"\nDone. Results: {OUTPUT_DIR}")