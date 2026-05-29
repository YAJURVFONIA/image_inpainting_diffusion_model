import sys
import os
import numpy as np
import torch as th
from PIL import Image

sys.path.insert(0, r"D:\project\guided-diffusion")

# ── CONFIGURATION ──────────────────────────────────────────────
CHECKPOINT  = r"D:\project\checkpoints\ema_0.9999_230000.pt"
STEP_NAME   = "step_230k"
OUTPUT_DIR  = rf"D:\project\samples\{STEP_NAME}"
NUM_SAMPLES = 16
BATCH_SIZE  = 4
IMAGE_SIZE  = 256
TIMESTEP_RESPACING = "250"
# ───────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

from guided_diffusion.script_util import create_model_and_diffusion

DEVICE = "cuda" if th.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

model_config = dict(
    image_size              = IMAGE_SIZE,
    num_channels            = 192,
    num_res_blocks          = 3,
    num_heads               = 4,
    num_head_channels       = 64,
    num_heads_upsample      = -1,
    attention_resolutions   = "32,16,8",
    channel_mult            = "",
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
    timestep_respacing      = TIMESTEP_RESPACING,
)

print(f"Loading checkpoint: {CHECKPOINT}")
model, diffusion = create_model_and_diffusion(**model_config)
state = th.load(CHECKPOINT, map_location="cpu")
model.load_state_dict(state)
model.to(DEVICE)
model.convert_to_fp16()
model.eval()
print("Model loaded successfully.")

print(f"Generating {NUM_SAMPLES} samples...")
all_images = []

with th.no_grad():
    while len(all_images) < NUM_SAMPLES:
        remaining     = NUM_SAMPLES - len(all_images)
        current_batch = min(BATCH_SIZE, remaining)

        sample = diffusion.p_sample_loop(
            model,
            (current_batch, 1, IMAGE_SIZE, IMAGE_SIZE),
            clip_denoised=True,
            model_kwargs={},
            progress=True,
        )

        # Convert from [-1, 1] → [0, 255] uint8
        sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
        sample = sample.permute(0, 2, 3, 1).cpu().numpy()
        all_images.extend(list(sample))
        print(f"  Generated {len(all_images)}/{NUM_SAMPLES}")

# Save individual PNGs
for i, arr in enumerate(all_images[:NUM_SAMPLES]):
    img = Image.fromarray(arr.squeeze(), mode="L")
    img.save(os.path.join(OUTPUT_DIR, f"sample_{i:04d}.png"))

# Save 4x4 grid
grid_size = 4
grid = Image.new("L", (IMAGE_SIZE * grid_size, IMAGE_SIZE * grid_size))
for idx in range(min(16, len(all_images))):
    r, c = divmod(idx, grid_size)
    img  = Image.fromarray(all_images[idx].squeeze(), mode="L")
    grid.paste(img, (c * IMAGE_SIZE, r * IMAGE_SIZE))

grid_path = os.path.join(OUTPUT_DIR, "grid_4x4.png")
grid.save(grid_path)

print(f"\nDone. Saved {NUM_SAMPLES} images to: {OUTPUT_DIR}")
print(f"Open this file to check quality: {grid_path}")