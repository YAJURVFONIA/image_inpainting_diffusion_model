# finetune_inpaint.py
# Fine-tune the trained diffusion model for explicit inpainting
# Modifies UNet to accept (noisy_image, mask, masked_image) as 3-channel input
# Run after base model reaches at least 130k steps

import sys
import os
import copy
import numpy as np
import torch as th
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

sys.path.insert(0, r"D:\project\guided-diffusion")

# ── CONFIGURATION ──────────────────────────────────────────────────
# Point to your best EMA checkpoint
BASE_CHECKPOINT = r"D:\project\checkpoints\ema_0.9999_500000.pt"

# Where to save fine-tuned checkpoints
SAVE_DIR        = r"D:\project\checkpoints\inpaint_finetune"

# Training data
IMG_DIR         = r"D:\project\processed\train\images"
MASK_DIR        = r"D:\project\processed\train\masks"

IMAGE_SIZE      = 256
BATCH_SIZE      = 2        # keep low — 3-channel input uses more VRAM
LR              = 3e-5     # lower than base training — fine-tuning needs careful steps
FINETUNE_STEPS  = 50000    # 50k steps is sufficient for good inpainting
SAVE_INTERVAL   = 5000     # save every 5k steps
LOG_INTERVAL    = 100
DEVICE          = "cuda" if th.cuda.is_available() else "cpu"
# ───────────────────────────────────────────────────────────────────

os.makedirs(SAVE_DIR, exist_ok=True)

print("=" * 55)
print("  Inpainting Fine-Tune")
print(f"  Base: {os.path.basename(BASE_CHECKPOINT)}")
print(f"  Steps: {FINETUNE_STEPS}  |  LR: {LR}  |  Batch: {BATCH_SIZE}")
print("=" * 55 + "\n")

# ── Load model ──────────────────────────────────────────────────────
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
    use_fp16                = False,   # FP32 for fine-tuning stability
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
print(f"Loaded: {BASE_CHECKPOINT}\n")

# ── Modify first conv layer: 1 channel → 3 channels ─────────────────
# The new 3 channels are:
#   Channel 0: noisy CT image  (same as before)
#   Channel 1: binary mask     (1=inpaint, 0=known)
#   Channel 2: masked CT image (real pixels where mask=0, zeros elsewhere)

print("Modifying input layer: 1 channel → 3 channels...")
old_conv = model.input_blocks[0][0]
print(f"  Old conv: in={old_conv.in_channels} out={old_conv.out_channels}")

new_conv = nn.Conv2d(
    in_channels  = 3,
    out_channels = old_conv.out_channels,
    kernel_size  = old_conv.kernel_size,
    stride       = old_conv.stride,
    padding      = old_conv.padding,
)

# Initialize weights carefully:
# Channel 0 (noisy image): copy original weights — preserves learned features
# Channel 1 (mask):        initialize to zeros — starts with no mask influence
# Channel 2 (masked image):initialize to zeros — learns from scratch
with th.no_grad():
    new_conv.weight[:, 0:1, :, :] = old_conv.weight.clone()
    new_conv.weight[:, 1:,  :, :] = 0.0
    if old_conv.bias is not None:
        new_conv.bias.copy_(old_conv.bias)

model.input_blocks[0][0] = new_conv
print(f"  New conv: in={new_conv.in_channels} out={new_conv.out_channels}")
print("  Channels 0 copied from pretrained, channels 1-2 zero-initialized.\n")

model.to(DEVICE)
model.train()

# ── Dataset ──────────────────────────────────────────────────────────

class InpaintDataset(Dataset):
    """
    Returns triplets: (image, mask, masked_image)

    Uses two types of samples in equal proportion:
    1. Real nodule masks from LIDC-IDRI annotations (7,500+ pairs)
    2. Synthetic random masks on clean slices (augmentation for diversity)

    This balance ensures the model learns both:
    - Realistic nodule-shaped inpainting (clinical use case)
    - General inpainting of arbitrary regions (better generalization)
    """
    def __init__(self, img_dir, mask_dir, image_size=256):
        self.img_dir   = img_dir
        self.mask_dir  = mask_dir
        self.size      = image_size

        # All image files
        self.all_imgs = sorted([
            f for f in os.listdir(img_dir) if f.endswith(".png")
        ])

        # Only files with real nodule masks
        print("Building nodule pair list...")
        self.nodule_pairs = []
        for fname in tqdm(os.listdir(mask_dir)):
            if not fname.endswith(".png"):
                continue
            mask_path = os.path.join(mask_dir, fname)
            mask = np.array(Image.open(mask_path))
            if mask.max() > 0:
                if os.path.exists(os.path.join(img_dir, fname)):
                    self.nodule_pairs.append(fname)

        print(f"  Nodule pairs : {len(self.nodule_pairs)}")
        print(f"  Total images : {len(self.all_imgs)}\n")

    def __len__(self):
        # Oversample so each epoch sees all nodule pairs multiple times
        return max(len(self.nodule_pairs) * 8, 50000)

    def _make_random_mask(self):
        """
        Generate a random synthetic inpainting mask.
        Variety of shapes mimics different clinical use cases.
        """
        import cv2
        mask = np.zeros((self.size, self.size), dtype=np.float32)
        shape = np.random.choice(["circle", "ellipse", "rect", "irregular"])
        cx = np.random.randint(40, self.size - 40)
        cy = np.random.randint(40, self.size - 40)

        if shape == "circle":
            r = np.random.randint(8, 28)
            cv2.circle(mask, (cx, cy), r, 1.0, -1)

        elif shape == "ellipse":
            rx = np.random.randint(8, 30)
            ry = np.random.randint(8, 20)
            angle = np.random.randint(0, 180)
            cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)

        elif shape == "rect":
            w = np.random.randint(12, 40)
            h = np.random.randint(12, 30)
            x1 = max(0, cx - w//2)
            y1 = max(0, cy - h//2)
            x2 = min(self.size-1, cx + w//2)
            y2 = min(self.size-1, cy + h//2)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 1.0, -1)

        elif shape == "irregular":
            # Polygon — closest to real nodule shapes
            n_pts = np.random.randint(5, 10)
            angles = np.sort(np.random.uniform(0, 2*np.pi, n_pts))
            radii  = np.random.uniform(8, 22, n_pts)
            pts = np.array([
                [int(cx + r*np.cos(a)), int(cy + r*np.sin(a))]
                for r, a in zip(radii, angles)
            ], dtype=np.int32)
            pts = np.clip(pts, 0, self.size-1)
            cv2.fillPoly(mask, [pts], 1.0)

        return mask

    def __getitem__(self, idx):
        # Alternate: 50% real nodule masks, 50% synthetic masks
        use_real_mask = (idx % 2 == 0) and len(self.nodule_pairs) > 0

        if use_real_mask:
            fname = self.nodule_pairs[idx % len(self.nodule_pairs)]
            img  = np.array(Image.open(
                os.path.join(self.img_dir, fname)
            )).astype(np.float32)
            mask = np.array(Image.open(
                os.path.join(self.mask_dir, fname)
            )).astype(np.float32) / 255.0
        else:
            fname = self.all_imgs[idx % len(self.all_imgs)]
            img  = np.array(Image.open(
                os.path.join(self.img_dir, fname)
            )).astype(np.float32)
            mask = self._make_random_mask()

        # Normalize image to [-1, 1]
        img_norm = img / 127.5 - 1.0

        # Masked image: keep real pixels where mask=0, zero out masked region
        masked_img = img_norm * (1.0 - mask)

        # Convert to tensors — all (1, H, W)
        img_t    = th.from_numpy(img_norm).unsqueeze(0).float()
        mask_t   = th.from_numpy(mask).unsqueeze(0).float()
        masked_t = th.from_numpy(masked_img).unsqueeze(0).float()

        return img_t, mask_t, masked_t


# ── Training setup ───────────────────────────────────────────────────

dataset  = InpaintDataset(IMG_DIR, MASK_DIR, IMAGE_SIZE)
loader   = DataLoader(
    dataset,
    batch_size  = BATCH_SIZE,
    shuffle     = True,
    num_workers = 0,
    drop_last   = True,
)
data_iter = iter(loader)

optimizer = AdamW(
    model.parameters(),
    lr           = LR,
    weight_decay = 0.0,
    betas        = (0.9, 0.999),
)

# Simple LR warmup for first 1000 steps
def get_lr(step, warmup_steps=1000):
    if step < warmup_steps:
        return step / warmup_steps
    return 1.0

scheduler = th.optim.lr_scheduler.LambdaLR(optimizer, get_lr)

# ── Training loop ────────────────────────────────────────────────────

print(f"Starting fine-tuning on {DEVICE}...\n")
loss_history = []

for step in range(1, FINETUNE_STEPS + 1):

    # Get next batch
    try:
        img, mask, masked = next(data_iter)
    except StopIteration:
        data_iter = iter(loader)
        img, mask, masked = next(data_iter)

    img    = img.to(DEVICE)
    mask   = mask.to(DEVICE)
    masked = masked.to(DEVICE)

    # Sample random timestep
    t = th.randint(0, diffusion.num_timesteps, (img.shape[0],), device=DEVICE)

    # Add noise to image at timestep t
    noise    = th.randn_like(img)
    noisy_img = diffusion.q_sample(img, t, noise=noise)

    # Concatenate 3 channels: [noisy_image, mask, masked_image]
    model_input = th.cat([noisy_img, mask, masked], dim=1)

    # Forward pass
    model_output = model(model_input, t)

    # Split output: (predicted_mean, predicted_variance) since learn_sigma=True
    pred, _ = th.split(model_output, 1, dim=1)

    # Loss: MSE between predicted noise and actual noise
    # Only compute loss inside the masked region — that is what we are learning
    masked_loss = ((pred - noise) ** 2 * mask).sum() / (mask.sum() + 1e-8)

    # Also add small loss outside mask to prevent degradation of unmasked knowledge
    unmasked_loss = ((pred - noise) ** 2 * (1 - mask)).mean() * 0.1

    loss = masked_loss + unmasked_loss

    # Backward
    optimizer.zero_grad()
    loss.backward()
    th.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    loss_history.append(loss.item())

    # Logging
    if step % LOG_INTERVAL == 0:
        avg_loss = sum(loss_history[-LOG_INTERVAL:]) / LOG_INTERVAL
        current_lr = optimizer.param_groups[0]['lr']
        print(f"step={step:6d}  loss={avg_loss:.4f}  "
              f"masked={masked_loss.item():.4f}  "
              f"lr={current_lr:.2e}")

    # Save checkpoint
    if step % SAVE_INTERVAL == 0:
        save_path = os.path.join(SAVE_DIR, f"inpaint_ft_{step:06d}.pt")
        th.save(model.state_dict(), save_path)
        print(f"\n  Checkpoint saved: {save_path}\n")

# Save final
final_path = os.path.join(SAVE_DIR, "inpaint_ft_final.pt")
th.save(model.state_dict(), final_path)
print(f"\nFine-tuning complete.")
print(f"Final model saved: {final_path}")