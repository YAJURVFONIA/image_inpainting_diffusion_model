# finetune_metal.py
# Fine-tune the diffusion model specifically for metal artifact removal
# Uses paired (artifact, clean, mask) triplets from simulation

import sys
import os
import numpy as np
import torch as th
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

sys.path.insert(0, r"D:\project\guided-diffusion")

# ── CONFIGURATION ──────────────────────────────────────────────────
# Use the same base checkpoint as nodule fine-tuning
# OR use the nodule fine-tuned model if you ran that already
# Using base model is safer — avoids domain confusion
BASE_CHECKPOINT = r"D:\project\checkpoints\ema_0.9999_500000.pt"

SAVE_DIR    = r"D:\project\checkpoints\metal_finetune"
ART_DIR     = r"D:/project/metal_finetune_data/artifact"
CLEAN_DIR   = r"D:/project/metal_finetune_data/clean"
MASK_DIR    = r"D:/project/metal_finetune_data/mask"

IMAGE_SIZE     = 256
BATCH_SIZE     = 2
LR             = 3e-5
FINETUNE_STEPS = 50000
SAVE_INTERVAL  = 5000
LOG_INTERVAL   = 100
DEVICE         = "cuda" if th.cuda.is_available() else "cpu"
# ───────────────────────────────────────────────────────────────────

os.makedirs(SAVE_DIR, exist_ok=True)

print("=" * 55)
print("  Metal Artifact Removal Fine-Tune")
print(f"  Base: {os.path.basename(BASE_CHECKPOINT)}")
print(f"  Steps: {FINETUNE_STEPS}")
print("=" * 55 + "\n")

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
    use_fp16                = False,
    use_new_attention_order = True,
    use_checkpoint          = False,
    dropout                 = 0.1,
    class_cond              = False,
    diffusion_steps         = 1000,
    noise_schedule          = "cosine",
    rescale_learned_sigmas  = False,
    rescale_timesteps       = False,
    use_kl                  = False,
    predict_xstart          = False,
    timestep_respacing      = "",
)

print("Loading base checkpoint...")
model, diffusion = create_model_and_diffusion(**model_config)
state = th.load(BASE_CHECKPOINT, map_location="cpu")
model.load_state_dict(state)

# Modify first conv: 1 channel → 3 channels (same as nodule fine-tuning)
# Channel 0: noisy artifact image
# Channel 1: inpainting mask
# Channel 2: artifact image with masked region zeroed out
print("Modifying input: 1 → 3 channels...")
old_conv = model.input_blocks[0][0]
new_conv  = nn.Conv2d(
    in_channels  = 3,
    out_channels = old_conv.out_channels,
    kernel_size  = old_conv.kernel_size,
    stride       = old_conv.stride,
    padding      = old_conv.padding,
)
with th.no_grad():
    new_conv.weight[:, 0:1, :, :] = old_conv.weight.clone()
    new_conv.weight[:, 1:,  :, :] = 0.0
    if old_conv.bias is not None:
        new_conv.bias.copy_(old_conv.bias)
model.input_blocks[0][0] = new_conv
model.to(DEVICE)
model.train()
print("Model ready.\n")


class MetalArtifactDataset(Dataset):
    """
    Dataset of (artifact_image, mask, clean_image) triplets.

    The key difference from nodule fine-tuning:
    - Input to model: the ARTIFACT image (corrupted)
    - Target: the CLEAN image (ground truth without metal)
    - The model learns: given an artifact image + mask,
      predict what the clean anatomy looks like underneath
    """
    def __init__(self, art_dir, clean_dir, mask_dir, size=256):
        self.art_dir   = art_dir
        self.clean_dir = clean_dir
        self.mask_dir  = mask_dir
        self.size      = size

        self.files = sorted([
            f for f in os.listdir(art_dir) if f.endswith(".png")
        ])
        print(f"Metal artifact pairs: {len(self.files)}")

    def __len__(self):
        return len(self.files) * 6   # oversample

    def __getitem__(self, idx):
        fname = self.files[idx % len(self.files)]

        # Load artifact (corrupted input) and clean (ground truth)
        art   = np.array(Image.open(
            os.path.join(self.art_dir,   fname)
        )).astype(np.float32)
        clean = np.array(Image.open(
            os.path.join(self.clean_dir, fname)
        )).astype(np.float32)
        mask  = np.array(Image.open(
            os.path.join(self.mask_dir,  fname)
        )).astype(np.float32) / 255.0

        # Normalize to [-1, 1]
        art_norm   = art   / 127.5 - 1.0
        clean_norm = clean / 127.5 - 1.0

        # Masked artifact image: keep artifact outside mask, zero inside
        masked_art = art_norm * (1.0 - mask)

        art_t     = th.from_numpy(art_norm).unsqueeze(0).float()
        mask_t    = th.from_numpy(mask).unsqueeze(0).float()
        masked_t  = th.from_numpy(masked_art).unsqueeze(0).float()
        clean_t   = th.from_numpy(clean_norm).unsqueeze(0).float()

        return art_t, mask_t, masked_t, clean_t


dataset  = MetalArtifactDataset(ART_DIR, CLEAN_DIR, MASK_DIR, IMAGE_SIZE)
loader   = DataLoader(
    dataset, batch_size=BATCH_SIZE,
    shuffle=True, num_workers=0, drop_last=True
)
data_iter = iter(loader)

optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.0)

def get_lr(step, warmup=1000):
    return min(step / warmup, 1.0)

scheduler = th.optim.lr_scheduler.LambdaLR(optimizer, get_lr)

print(f"Training on {DEVICE} for {FINETUNE_STEPS} steps...\n")

loss_log = []

for step in range(1, FINETUNE_STEPS + 1):
    try:
        art, mask, masked_art, clean = next(data_iter)
    except StopIteration:
        data_iter = iter(loader)
        art, mask, masked_art, clean = next(data_iter)

    art       = art.to(DEVICE)
    mask      = mask.to(DEVICE)
    masked_art= masked_art.to(DEVICE)
    clean     = clean.to(DEVICE)

    # Timestep
    t = th.randint(0, diffusion.num_timesteps, (clean.shape[0],), device=DEVICE)

    # Add noise to the CLEAN image (this is the target we are learning to predict)
    noise     = th.randn_like(clean)
    noisy_clean = diffusion.q_sample(clean, t, noise=noise)

    # Model input: [noisy_clean, mask, masked_artifact]
    # The model sees: where the noise is + where the mask is + context from artifact
    model_input = th.cat([noisy_clean, mask, masked_art], dim=1)

    # Forward pass
    model_output = model(model_input, t)
    pred, _      = th.split(model_output, 1, dim=1)

    # Primary loss: predict noise in the masked region (artifact area)
    masked_loss   = ((pred - noise) ** 2 * mask).sum() / (mask.sum() + 1e-8)

    # Secondary loss: preserve quality in unmasked regions
    unmasked_loss = ((pred - noise) ** 2 * (1 - mask)).mean() * 0.05

    loss = masked_loss + unmasked_loss

    optimizer.zero_grad()
    loss.backward()
    th.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    loss_log.append(loss.item())

    if step % LOG_INTERVAL == 0:
        avg = sum(loss_log[-LOG_INTERVAL:]) / LOG_INTERVAL
        lr  = optimizer.param_groups[0]['lr']
        print(f"step={step:6d}  loss={avg:.4f}  "
              f"masked={masked_loss.item():.4f}  lr={lr:.2e}")

    if step % SAVE_INTERVAL == 0:
        path = os.path.join(SAVE_DIR, f"metal_ft_{step:06d}.pt")
        th.save(model.state_dict(), path)
        print(f"\n  Saved: {path}\n")

final = os.path.join(SAVE_DIR, "metal_ft_final.pt")
th.save(model.state_dict(), final)
print(f"\nDone. Final model: {final}")