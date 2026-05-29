# infer_metal_finetuned.py
# Inference using the metal artifact fine-tuned model

import sys
import os
import numpy as np
import torch as th
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, r"D:\project\RePaint")
sys.path.insert(0, r"D:\project\guided-diffusion")

CHECKPOINT  = r"D:\project\checkpoints\metal_finetune\metal_ft_final.pt"
ART_DIR     = r"D:\project\metal_artifact_test\artifact"
MASK_DIR    = r"D:\project\metal_artifact_test\mask"
CLEAN_DIR   = r"D:\project\metal_artifact_test\clean"
OUTPUT_DIR  = r"D:\project\results\metal_finetuned"
IMAGE_SIZE  = 256
DEVICE      = "cuda" if th.cuda.is_available() else "cpu"
T           = 250

os.makedirs(os.path.join(OUTPUT_DIR, "inpainted"),  exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "comparison"), exist_ok=True)

from guided_diffusion.script_util import create_model_and_diffusion

model_config = dict(
    image_size=IMAGE_SIZE, num_channels=192, num_res_blocks=3,
    num_heads=4, num_head_channels=64, num_heads_upsample=-1,
    channel_mult="", attention_resolutions="32,16,8",
    learn_sigma=True, resblock_updown=True, use_scale_shift_norm=True,
    use_fp16=False, use_new_attention_order=True, use_checkpoint=False,
    dropout=0.0, class_cond=False, diffusion_steps=1000,
    noise_schedule="cosine", rescale_learned_sigmas=False,
    rescale_timesteps=False, use_kl=False, predict_xstart=False,
    timestep_respacing=str(T),
)

model, diffusion = create_model_and_diffusion(**model_config)
old_conv = model.input_blocks[0][0]
new_conv = nn.Conv2d(3, old_conv.out_channels,
                     old_conv.kernel_size, old_conv.stride, old_conv.padding)
model.input_blocks[0][0] = new_conv

print(f"Loading: {CHECKPOINT}")
model.load_state_dict(th.load(CHECKPOINT, map_location="cpu"))
model.to(DEVICE)
model.eval()
print("Ready.\n")


def remove_artifact(model, diffusion, artifact, mask):
    masked_art = artifact * (1.0 - mask)

    # Wrapper that intercepts the model call inside p_sample
    # p_sample passes x (1-channel noisy image) to the model
    # but our fine-tuned model needs 3 channels
    # This wrapper adds mask and masked_art before the forward pass
    class WrappedModel(th.nn.Module):
        def __init__(self, base_model, mask, masked_art):
            super().__init__()
            self.base_model  = base_model
            self.mask        = mask
            self.masked_art  = masked_art

        def forward(self, x, t, **kwargs):
            # x is (B, 1, H, W) — the noisy image
            # concat to (B, 3, H, W) before passing to fine-tuned model
            model_input = th.cat([x, self.mask, self.masked_art], dim=1)
            return self.base_model(model_input, t, **kwargs)

    wrapped = WrappedModel(model, mask, masked_art)

    with th.no_grad():
        x = th.randn_like(artifact)

        for t_val in tqdm(range(T-1, -1, -1),
                          desc="  Removing artifact", leave=False):
            t_batch = th.tensor([t_val], device=DEVICE)

            # Now pass x (1-channel) to p_sample with the wrapped model
            # The wrapper adds the extra channels internally
            out    = diffusion.p_sample(
                wrapped,
                x,               # 1-channel — p_sample is happy
                t_batch,
                clip_denoised=True,
                model_kwargs={},
            )
            x_prev = out["sample"]

            if t_val > 0:
                noise     = th.randn_like(artifact)
                art_noisy = diffusion.q_sample(artifact, t_batch, noise=noise)
                x = art_noisy * (1 - mask) + x_prev * mask
            else:
                x = artifact * (1 - mask) + x_prev * mask

    return x


def to_np(t):
    return ((t.squeeze().cpu().numpy()+1)*127.5).clip(0,255).astype(np.uint8)


fnames = sorted([f for f in os.listdir(ART_DIR) if f.endswith(".png")])
print(f"Processing {len(fnames)} cases...\n")

for idx, fname in enumerate(fnames):
    print(f"[{idx+1}/{len(fnames)}] {fname}")

    art  = np.array(Image.open(os.path.join(ART_DIR,  fname)).convert("L"))
    mask = np.array(Image.open(os.path.join(MASK_DIR, fname)).convert("L"))

    art_t  = th.from_numpy(art.astype(np.float32)/127.5-1).unsqueeze(0).unsqueeze(0).to(DEVICE)
    mask_t = th.from_numpy(mask.astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)

    result = remove_artifact(model, diffusion, art_t, mask_t)

    # Save comparison: artifact | mask | result | clean ground truth
    panels = [np.stack([to_np(art_t)]*3, axis=-1)]
    overlay = np.stack([to_np(art_t)]*3, axis=-1)
    overlay[(mask > 127)] = [255, 50, 50]
    panels.append(overlay)
    panels.append(np.stack([to_np(result)]*3, axis=-1))

    clean_path = os.path.join(CLEAN_DIR, fname)
    if os.path.exists(clean_path):
        clean_np = np.array(Image.open(clean_path).convert("L"))
        panels.append(np.stack([clean_np]*3, axis=-1))

    Image.fromarray(np.concatenate(panels, axis=1)).save(
        os.path.join(OUTPUT_DIR, "comparison", fname)
    )
    Image.fromarray(to_np(result)).save(
        os.path.join(OUTPUT_DIR, "inpainted", fname)
    )

print(f"\nDone. Results: {OUTPUT_DIR}")