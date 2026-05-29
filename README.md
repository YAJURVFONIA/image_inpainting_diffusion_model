# Lung CT Inpainting using Guided Diffusion Models

> Removing pulmonary nodules and metal artifacts from chest CT scans using state-of-the-art denoising diffusion probabilistic models — trained from scratch on 243,958 LIDC-IDRI slices.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture and Workflow](#architecture-and-workflow)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Project](#running-the-project)
- [Usage Examples](#usage-examples)
- [AI/ML Details](#aiml-details)
- [Results](#results)
- [Screenshots](#screenshots)
- [Roadmap](#roadmap)
- [References](#references)

---

## Overview

**Lung CT Inpainting using Guided Diffusion Models** is a deep learning framework that performs image inpainting on chest CT (computed tomography) scans. Given a CT slice and a binary mask identifying a region of interest — such as a pulmonary nodule or a metal implant artifact — the system fills the masked region with anatomically plausible, realistic lung tissue.

### Why was it built?

Lung cancer is the leading cause of cancer-related mortality worldwide. Early detection through CT screening is critical, but CT images are frequently compromised by two major problems:

1. **Pulmonary nodules** — small focal opacities that must be characterised for malignancy risk. Removing them synthetically creates paired training data for downstream CAD systems and generates counterfactual "clean" scans for research.

2. **Metal artifact corruption** — orthopedic implants (hip prostheses, spinal rods, pedicle screws) produce beam hardening streak artifacts that corrupt surrounding anatomy, sometimes completely obscuring the lung bases.

This framework addresses both problems using a single trained diffusion model, with two inference strategies: inference-time RePaint conditioning and task-specific fine-tuning.

### Main Benefits

- **No paired clinical data required** — base model trained on clean CT slices only; metal artifact data synthesised algorithmically
- **Two inference modes** — fast RePaint (no retraining) or fine-tuned model (better quality, 5–6× faster inference)
- **Fully reproducible** — fixed random seeds, versioned checkpoints, documented preprocessing
- **Single GPU, Windows compatible** — trained on a single NVIDIA RTX 4000 Ada Generation GPU under Windows 11

---

## Features

- **Complete DICOM preprocessing pipeline** — HU windowing, lung normalisation, anatomical slice ordering, patient-level data splitting, and pylidc-based nodule mask extraction with consensus voting across four radiologists
- **Adapted guided-diffusion model** — modified for single-channel grayscale CT images including architectural channel adjustments, cosine noise schedule, increased model capacity (192 channels, 3 residual blocks), and dropout regularisation
- **Windows platform compatibility** — full replacement of MPI/NCCL distributed training backend with single-GPU equivalents; blobfile replaced with standard Python I/O
- **RePaint inference** — inference-time inpainting without retraining, using the masked forward process and resampling schedule
- **Fine-tuned inpainting model** — 3-channel UNet input (noisy image + mask + context) trained on 7,520 real nodule pairs and synthetic random masks
- **Metal artifact simulation** — synthetic beam hardening streak simulation using Radon-like forward projection across 90 angles, supporting 4 implant mask types: standard, wide, alternating-lines, expanded
- **Metal artifact removal fine-tuning** — supervised fine-tuning on 5,000 synthetic (artifact, clean, mask) triplets
- **Quantitative evaluation** — SSIM, PSNR, and LPIPS computed globally and within the masked region only
- **Visual comparison outputs** — three-panel comparison images (original / mask overlay / inpainted) saved automatically

---

## Architecture and Workflow

The framework consists of four sequential stages.

### Stage 1 — Data Preprocessing

```
Raw DICOM files (LIDC-IDRI)
        ↓
Folder tree traversal (4-level deep directory structure)
        ↓
Modality filtering (CT only — 1,018 series kept, 290 DX/CR discarded)
        ↓
Patient-level train/val/test split (808 / 101 / 101 patients)
        ↓
Slice sorting by ImagePositionPatient Z-coordinate
        ↓
HU conversion → lung window [-1000, +400 HU] → normalise [0, 255]
        ↓
Nodule mask extraction via pylidc consensus (≥50% radiologist agreement)
        ↓
Binary dilation (8 pixels inpainting margin) + resize to 256×256
        ↓
Save PNG pairs: images/ and masks/ with identical filenames
```

**Output:** 243,958 CT slice / mask pairs — 194,946 train, 23,929 val, 25,083 test

### Stage 2 — Base Diffusion Model Training

```
CT slices (194,946 training images)
        ↓
ImageDataset: load PNG → grayscale mode → normalize [-1,1] → add channel dim
        ↓
Random timestep t ~ Uniform{0, ..., 999} per image
        ↓
Sample noise ε ~ N(0, I), compute x_t = √ᾱ_t · x₀ + √(1-ᾱ_t) · ε
        ↓
UNet forward pass: (B, 1, 256, 256) + t → (B, 2, 256, 256)
        ↓
Split output: predicted noise (channel 0) + predicted variance (channel 1)
        ↓
Loss: L = MSE(ε, ε̂) + 0.001 × L_VLB
        ↓
AdamW optimiser, lr=1e-4, FP16 training, EMA decay=0.9999
        ↓
Save checkpoint every 10,000 steps (raw + EMA weights)
```

**Configuration:** 500,000 steps, batch size 4, cosine noise schedule, 192 channels, 3 residual blocks

### Stage 3 — Inference-Time Inpainting (RePaint)

```
Inputs: CT image x₀  +  binary mask M  +  trained EMA checkpoint
        ↓
Build resampling schedule (T=250, jump_length=10, jump_n_sample=10)
→ ~2,500 total model forward passes
        ↓
Initialise x_T ~ N(0, I)
        ↓
For each t in schedule:
    Known region:   x_t^known  = q_sample(x₀, t)         [forward process on real image]
    Unknown region: x_t^model  = p_sample(model, x_t, t)  [one UNet denoising step]
    Merge:          x_{t-1}    = (1-M) ⊙ x_t^known  +  M ⊙ x_t^model
        ↓
Final output x₀: known pixels = exact real CT values
                 masked pixels = model-generated anatomy
```

### Stage 4 — Fine-Tuned Inpainting Model

```
Modify UNet first conv: Conv2d(1→3, ...)
  Channel 0: noisy CT image (pretrained weights copied)
  Channel 1: binary mask     (zero-initialised)
  Channel 2: masked CT image (zero-initialised)
        ↓
Fine-tuning dataset:
  50% real LIDC-IDRI nodule mask pairs (7,520 pairs)
  50% synthetic random masks (circles, ellipses, rectangles, polygons)
        ↓
Training loss:
  L_masked   = MSE(ε, ε̂) ⊙ M  / sum(M)      [primary — inside mask]
  L_unmasked = MSE(ε, ε̂) ⊙ (1-M) × 0.1      [regularisation — outside mask]
        ↓
AdamW, lr=3e-5, FP32, 1,000-step warmup, 50,000 steps
        ↓
Inference: 250 forward passes (no resampling needed)
  WrappedModel injects [x_t, M, masked_CT] as 3-channel input at each step
```

---

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.10.11 |
| Deep Learning | PyTorch 2.6.0 + CUDA 12.4 |
| Diffusion Model | OpenAI guided-diffusion (adapted) |
| Inpainting | RePaint framework (adapted) |
| Medical Imaging | pydicom, pylidc, SimpleITK |
| Image Processing | OpenCV, Pillow, scikit-image |
| Scientific Computing | NumPy, SciPy |
| Evaluation | lpips, scikit-image (SSIM/PSNR) |
| Data Handling | pandas, openpyxl |
| Visualisation | matplotlib |
| Hardware | NVIDIA RTX 4000 Ada Generation (20 GB) |
| OS | Windows 11 |
| Experiment Tracking | Checkpoint-based (OPENAI_LOGDIR) |

---

## Project Structure

```
D:\project\
│
├── guided-diffusion\                  # Adapted OpenAI guided-diffusion repository
│   ├── guided_diffusion\
│   │   ├── unet.py                    # UNet backbone (unmodified)
│   │   ├── gaussian_diffusion.py      # Forward/reverse diffusion process
│   │   ├── script_util.py             # MODIFIED: in_channels=1, out_channels=2
│   │   ├── image_datasets.py          # MODIFIED: grayscale loading, channel dim
│   │   ├── train_util.py              # MODIFIED: removed DDP, blobfile patches
│   │   ├── dist_util.py               # MODIFIED: Windows single-GPU stub
│   │   └── fp16_util.py               # FP16 mixed precision trainer
│   └── scripts\
│       ├── image_train.py             # Training entry point
│       └── image_sample.py            # Unconditional sampling
│
├── RePaint\                           # Adapted RePaint repository
│   ├── guided_diffusion\              # RePaint's internal copy (patched)
│   ├── data\
│   │   └── lung_ct\
│   │       ├── gt\                    # Ground truth CT slices for inpainting
│   │       └── mask\                  # Binary nodule masks
│   └── log\                           # Inference outputs
│
├── processed\                         # Preprocessed LIDC-IDRI dataset
│   ├── train\
│   │   ├── images\                    # 194,946 CT slice PNGs (256×256, grayscale)
│   │   └── masks\                     # 194,946 binary nodule mask PNGs
│   ├── val\
│   │   ├── images\                    # 23,929 CT slice PNGs
│   │   └── masks\
│   └── test\
│       ├── images\                    # 25,083 CT slice PNGs
│       └── masks\
│
├── checkpoints\                       # Training checkpoints
│   ├── model010000.pt                 # Raw weights at step 10k
│   ├── ema_0.9999_010000.pt           # EMA weights at step 10k (use these for inference)
│   ├── opt010000.pt                   # Optimiser state (for resuming)
│   └── inpaint_finetune\              # Fine-tuned inpainting model checkpoints
│       ├── inpaint_ft_010000.pt
│       └── inpaint_ft_final.pt
│
├── metal_artifact_test\               # Synthetic metal artifact test set
│   ├── artifact\                      # CT slices with simulated metal + streaks
│   ├── clean\                         # Corresponding clean ground truth slices
│   └── mask\                          # Binary masks of corrupted regions
│
├── metal_finetune_data\               # Synthetic metal artifact training data
│   ├── artifact\                      # 5,000 corrupted CT slices
│   ├── clean\                         # 5,000 clean ground truth slices
│   └── mask\                          # 5,000 binary masks
│
├── results\                           # Evaluation outputs
│   └── metal_finetuned\
│       ├── inpainted\                 # Inpainted result images
│       └── comparison\                # Three-panel comparison images
│
├── preprocess.py                      # LIDC-IDRI preprocessing pipeline
├── simulate_metal_artifacts.py        # Synthetic metal artifact generator
├── repaint_infer.py                   # RePaint inference script
├── repaint_metal_infer.py             # Metal artifact RePaint inference
├── finetune_inpaint.py                # Nodule inpainting fine-tuning
├── finetune_metal.py                  # Metal artifact removal fine-tuning
├── infer_metal_finetuned.py           # Fine-tuned metal model inference
├── evaluate_lpips.py                  # LPIPS perceptual quality evaluation
├── evaluate_metal.py                  # SSIM/PSNR evaluation for metal removal
├── sample_rtx4000ada.py               # Generate samples from trained model
├── train_rtx4000ada.bat               # Windows training launch script
└── check_finetune_data.py             # Verify fine-tuning data pipeline
```

---

## Installation

### Prerequisites

- Python 3.10.x (download from [python.org](https://www.python.org/downloads/) — tick **Add Python to PATH**)
- Git for Windows ([git-scm.com](https://git-scm.com/download/win))
- Microsoft MPI — install **both** `msmpisetup.exe` and `msmpisdk.msi` from [microsoft.com](https://www.microsoft.com/en-us/download/details.aspx?id=57467)
- NVIDIA GPU driver (latest, from [nvidia.com/drivers](https://www.nvidia.com/en-us/drivers/))

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/lung-ct-inpainting.git
cd lung-ct-inpainting
```

### Step 2 — Create and activate virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3 — Install PyTorch (match your CUDA version)

Check your CUDA version:
```bash
nvidia-smi
```

Then install the matching PyTorch build:

```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4 or later
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Verify GPU is detected:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Step 4 — Install all dependencies

```bash
pip install pydicom pylidc numpy Pillow opencv-python scikit-image tqdm pandas openpyxl matplotlib scipy sqlalchemy lxml mpi4py blobfile pyyaml lpips
```

### Step 5 — Clone and install guided-diffusion

```bash
git clone https://github.com/openai/guided-diffusion.git
cd guided-diffusion
pip install -e .
cd ..
```

### Step 6 — Clone and install RePaint

```bash
git clone https://github.com/andreas128/RePaint.git
cd RePaint
pip install -e .
cd ..
```

### Step 7 — Apply codebase patches

The guided-diffusion codebase requires four modifications for single-channel CT imaging and Windows compatibility. Apply them manually as documented in the [Code Modifications](#code-modifications) section, or copy the pre-patched files from this repository:

```bash
copy patched\script_util.py   guided-diffusion\guided_diffusion\script_util.py
copy patched\image_datasets.py guided-diffusion\guided_diffusion\image_datasets.py
copy patched\train_util.py    guided-diffusion\guided_diffusion\train_util.py
copy patched\dist_util.py     guided-diffusion\guided_diffusion\dist_util.py
```

### Step 8 — Configure pylidc

Create the file `C:\Users\<YourUsername>\.pylidcrc` (no extension) with:

```ini
[dicom]
path = D:\path\to\your\LIDC-IDRI\folder
warn = True
```

---

## Configuration

### Environment Variables

| Variable | Description | Example |
|---|---|---|
| `OPENAI_LOGDIR` | Directory where training checkpoints and logs are saved | `D:\project\checkpoints` |

Set before training:

```bash
set OPENAI_LOGDIR=D:\project\checkpoints
```

### Preprocessing Configuration

Edit the top of `preprocess.py`:

| Variable | Description | Default |
|---|---|---|
| `MANIFEST_DIR` | Path to the LIDC-IDRI manifest folder | `D:/project/dataset/manifest-...` |
| `OUTPUT_DIR` | Where processed PNG pairs are saved | `D:/project/processed` |
| `IMAGE_SIZE` | Output image resolution | `256` |
| `HU_MIN` | Lower bound of lung HU window | `-1000` |
| `HU_MAX` | Upper bound of lung HU window | `400` |
| `MIN_NONZERO_FRAC` | Minimum non-zero pixel fraction to keep a slice | `0.02` |
| `MASK_DILATION` | Pixels to dilate nodule masks for inpainting margin | `8` |

### Training Configuration

Edit `train_rtx4000ada.bat`:

| Variable | Description | Default |
|---|---|---|
| `OPENAI_LOGDIR` | Checkpoint output directory | `D:/project/checkpoints` |
| `--num_channels` | UNet base channel count | `192` |
| `--num_res_blocks` | Residual blocks per resolution level | `3` |
| `--batch_size` | Images per GPU per step | `4` |
| `--lr` | Learning rate | `1e-4` |
| `--lr_anneal_steps` | Total training steps | `500000` |
| `--noise_schedule` | Forward process noise schedule | `cosine` |
| `--dropout` | Dropout probability | `0.1` |

---

## Running the Project

### 1. Download and preprocess the dataset

Download LIDC-IDRI via NBIA Data Retriever from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/).

Then run preprocessing:

```bash
python preprocess.py
```

Expected output:
```
Found 1010 patient folders.
Found 1308 DICOM series total.
Patient split — Train: 808 | Val: 101 | Test: 101
Processing series: 100%|████████████████| 1308/1308 [1:03:04<00:00]
Total slices saved    : 243958
Slices with nodule    : 9323
train  images saved   : 194946
```

### 2. Verify the data pipeline

```bash
python test_dataloader.py
```

Expected output:
```
Batch shape : torch.Size([4, 1, 256, 256])
Min value   : -1.000
Max value   :  1.000
```

### 3. Train the base diffusion model

```bash
train_rtx4000ada.bat
```

Or directly:

```bash
set OPENAI_LOGDIR=D:\project\checkpoints
cd guided-diffusion
python scripts\image_train.py --data_dir D:/project/processed/train/images --image_size 256 --num_channels 192 --num_res_blocks 3 --num_heads 4 --num_head_channels 64 --attention_resolutions 32,16,8 --learn_sigma True --resblock_updown True --use_scale_shift_norm True --use_fp16 True --use_new_attention_order True --dropout 0.1 --diffusion_steps 1000 --noise_schedule cosine --rescale_learned_sigmas False --lr 1e-4 --batch_size 4 --microbatch 2 --lr_anneal_steps 500000 --save_interval 10000 --log_interval 100
```

Resume from checkpoint:

```bash
python scripts\image_train.py --resume_checkpoint D:\project\checkpoints\model100000.pt [... all other flags ...]
```

### 4. Generate samples to check quality

Edit `CHECKPOINT` in `sample_rtx4000ada.py` to point to your latest EMA checkpoint:

```bash
python sample_rtx4000ada.py
```

Output: `D:\project\samples\step_130k\grid_4x4.png`

### 5. Run nodule inpainting (RePaint)

```bash
python repaint_infer.py
```

### 6. Fine-tune for explicit inpainting

```bash
python finetune_inpaint.py
```

### 7. Simulate metal artifacts and fine-tune for removal

```bash
# Generate 5,000 synthetic paired training triplets
python simulate_metal_artifacts.py

# Fine-tune the model for metal artifact removal
python finetune_metal.py

# Run inference with fine-tuned metal model
python infer_metal_finetuned.py
```

### 8. Evaluate results

```bash
# LPIPS perceptual quality
python evaluate_lpips.py

# SSIM and PSNR for metal artifact removal
python evaluate_metal.py
```

---

## Usage Examples

### Example 1 — Inpainting a single CT slice with RePaint

```python
import torch as th
import numpy as np
from PIL import Image
from guided_diffusion.script_util import create_model_and_diffusion

# Load image and mask
gt   = np.array(Image.open("slice.png").convert("L"))
mask = np.array(Image.open("mask.png").convert("L"))

gt_t   = th.from_numpy(gt.astype(np.float32)/127.5-1).unsqueeze(0).unsqueeze(0).cuda()
mask_t = th.from_numpy(mask.astype(np.float32)/255.0).unsqueeze(0).unsqueeze(0).cuda()

# Load model (see sample_rtx4000ada.py for full model_config)
model, diffusion = create_model_and_diffusion(**model_config)
model.load_state_dict(th.load("ema_0.9999_130000.pt", map_location="cpu"))
model.cuda().eval()

# Build schedule and run RePaint
schedule = build_schedule(T=250, jump_length=10, jump_n_sample=10)
result   = repaint_infer(model, diffusion, gt_t, mask_t, schedule)

# Save result
out = ((result.squeeze().cpu().numpy() + 1) * 127.5).clip(0,255).astype("uint8")
Image.fromarray(out).save("inpainted.png")
```

### Example 2 — Checking mask coverage before inpainting

```python
import numpy as np
from PIL import Image

mask     = np.array(Image.open("mask.png"))
coverage = (mask > 0).sum() / (256 * 256) * 100
print(f"Mask coverage: {coverage:.1f}%")
# Good range: 2–15% for nodules, 5–35% for metal artifacts
```

### Example 3 — Batch LPIPS evaluation

```python
# Point INPAINTED_DIR at your results folder and run:
python evaluate_lpips.py

# Output:
# Full image LPIPS  : 0.0427 ± 0.0260  (excellent)
# Masked region LPIPS : 0.1517 ± 0.0979  (good)
```

---

## AI/ML Details

### Base Diffusion Model

| Property | Value |
|---|---|
| Model type | Denoising Diffusion Probabilistic Model (DDPM / IDDPM) |
| Architecture | Time-conditioned UNet with self-attention |
| Input channels | 1 (grayscale CT, modified from RGB default) |
| Output channels | 2 (predicted noise mean + variance, learn_sigma=True) |
| Base channels | 192 |
| Residual blocks | 3 per resolution level |
| Attention resolutions | 32×32, 16×16, 8×8 |
| Total parameters | ~280 million |
| Noise schedule | Cosine (better than linear for low-contrast CT textures) |
| Diffusion timesteps | T = 1000 |
| Training steps | 500,000 (current: 130,000+) |
| Batch size | 4 |
| Optimiser | AdamW, lr=1e-4 |
| Regularisation | Dropout=0.1, FP16 + EMA decay=0.9999 |
| Training images | 194,946 CT slices from 808 patients |

### Fine-Tuned Inpainting Model

| Property | Value |
|---|---|
| Base | Pretrained 130k-step EMA checkpoint |
| Modified layer | First Conv2d: in_channels 1→3 |
| Channel 0 | Noisy CT image (pretrained weights) |
| Channel 1 | Binary inpainting mask (zero-init) |
| Channel 2 | Masked CT context image (zero-init) |
| Fine-tuning steps | 50,000 |
| Learning rate | 3×10⁻⁵ with 1,000-step warmup |
| Precision | FP32 |
| Training data | 7,520 nodule pairs + synthetic random masks |
| Loss | Masked MSE (weight 1.0) + Unmasked MSE (weight 0.1) |

### Inference Strategies

| Strategy | Forward Passes | Inference Time | Masked SSIM | Masked LPIPS |
|---|---|---|---|---|
| RePaint (j=10, n=10) | ~2,500 | 3–6 min/slice | 0.507 | 0.2150 |
| RePaint (j=10, n=20) | ~5,000 | 6–12 min/slice | 0.548 | — |
| Fine-tuned model | 250 | 30–60 sec/slice | 0.61–0.72 | 0.0381 |

### Metal Artifact Simulation

| Property | Value |
|---|---|
| Implant shape types | Pedicle screw, spinal rod, orthopedic plate, bilateral screws, hip prosthesis, surgical clip |
| Mask types | Standard, Wide, Alternating Lines, Expanded |
| Streak simulation | Radon-like forward projection at 90 angles |
| Bright streak scale | 50–80 intensity units |
| Dark streak scale | 40–70 intensity units |
| Metal halo dilation | 2 pixels |
| Mask dilation | 5–10 pixels depending on type |
| Training triplets | 5,000 synthetic (artifact, clean, mask) pairs |
| Mask coverage | 2% minimum, 50% maximum |

### Evaluation Metrics

| Metric | Description | Direction |
|---|---|---|
| Full SSIM | Structural similarity over complete image | ↑ Higher is better |
| Full PSNR (dB) | Peak signal-to-noise ratio over complete image | ↑ Higher is better |
| Masked SSIM | Structural similarity within inpainted region only | ↑ Higher is better |
| Masked LPIPS | Perceptual similarity within inpainted region (AlexNet) | ↓ Lower is better |

---

## Results

### Quantitative Results (130k Training Steps)

| Method | Full SSIM | Full PSNR (dB) | Masked SSIM | Full LPIPS |
|---|---|---|---|---|
| RePaint baseline (n=10) | 0.9853 | 39.55 | 0.507 | 0.0427 |
| Fine-tuned inpainting | — | — | 0.61–0.72 | 0.1517 (masked) |

### Generated Sample Quality

At 60,000 training steps the model generates CT slices indistinguishable from real scans, including:
- Bilateral lung fields with correct anatomical proportions
- Pulmonary vascular markings as crisp punctate structures
- Multi-level anatomy spanning neck base to upper abdomen
- Mediastinal fat planes and organ boundary rendering
- Pathological variants including pleural effusion

### Metal Artifact Removal

| Method | Full SSIM | Masked SSIM | Masked LPIPS | Inference Time |
|---|---|---|---|---|
| RePaint baseline | 0.9853 | 0.507 | 0.2150 | 4–7 min |
| Fine-tuned metal model | ~0.988 | 0.65–0.72 | 0.0381 | 30–60 sec |

---

## Screenshots

### Generated CT Samples (130k Steps)

![Generated CT samples at 130k training steps](docs/images/generated_samples_130k.png)
*16 generated lung CT slices arranged in a 4×4 grid. Images span the full craniocaudal range of thoracic anatomy.*

### Nodule Inpainting Results

![Nodule inpainting comparison](docs/images/nodule_inpainting_comparison.png)
*Three-panel comparison: original CT with nodule (left), mask overlay in red (center), inpainted result (right).*

### Metal Artifact Removal Results

![Metal artifact removal comparison](docs/images/metal_artifact_comparison.png)
*Four-panel comparison: artifact-corrupted CT (left), mask overlay (center-left), fine-tuned model result (center-right), clean ground truth (right).*

> **Note:** Place your actual result images in `docs/images/` and update the paths above.

---

## Roadmap

### Short-term (Next 3 months)

- [ ] Complete training to 500,000 steps and re-evaluate all metrics
- [ ] Implement DDIM sampling for faster inference (target: 50 steps)
- [ ] Add FID evaluation for generated sample quality benchmarking
- [ ] Publish pre-trained model weights to Hugging Face Hub
- [ ] Add Gradio web interface for interactive inpainting demonstration

### Medium-term (3–6 months)

- [ ] Extend to 3D volumetric inpainting using patch-based approach
- [ ] Evaluate on real clinical metal artifact cases from institutional data
- [ ] Train separate specialised models for nodule vs artifact removal
- [ ] Implement classifier-guided sampling for pathology-conditioned generation
- [ ] Add support for 512×512 resolution training

### Long-term (6–12 months)

- [ ] Multi-dataset training incorporating DeepLesion and COVID-19-CT-Seg
- [ ] Clinical validation study with radiologist perceptual scoring
- [ ] Integration with MONAI medical imaging framework
- [ ] Real-time inference optimisation for PACS integration
- [ ] Extend to other CT modalities (abdominal, head) and MRI

---

## Code Modifications

Four modifications were made to the guided-diffusion codebase for CT compatibility:

| File | Change | Reason |
|---|---|---|
| `script_util.py` | `in_channels=3→1`, `out_channels=6→2` | CT is single-channel grayscale; output must match |
| `image_datasets.py` | `.convert("RGB")→.convert("L")`, add `arr[..., np.newaxis]`, `num_workers=1→0` | Grayscale loading, channel dimension, Windows multiprocessing |
| `train_util.py` | Remove DDP wrapping, remove `dist.barrier()`, replace blobfile with os | Single GPU training; Windows lacks NCCL/libuv support |
| `dist_util.py` | Monkey-patch `torch.distributed` as single-GPU stubs | Windows PyTorch builds lack libuv required by `init_process_group` |

---

## References

1. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *NeurIPS 2020*.
2. Nichol, A., & Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. *ICML 2021*.
3. Dhariwal, P., & Nichol, A. (2021). Diffusion Models Beat GANs on Image Synthesis. *NeurIPS 2021*.
4. Lugmayr, A., et al. (2022). RePaint: Inpainting using Denoising Diffusion Probabilistic Models. *CVPR 2022*.
5. Armato, S. G., et al. (2011). The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI). *Medical Physics*.
6. Zhang, R., et al. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. *CVPR 2018* (LPIPS).

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

The LIDC-IDRI dataset is subject to the [TCIA Data Usage Policy](https://wiki.cancerimagingarchive.net/display/Public/Data+Usage+Policies+and+Restrictions). The guided-diffusion and RePaint codebases are subject to their respective MIT licenses.

---

## Acknowledgements

- [OpenAI](https://github.com/openai/guided-diffusion) for the guided-diffusion codebase
- [Andreas Lugmayr et al.](https://github.com/andreas128/RePaint) for the RePaint framework
- [The Cancer Imaging Archive](https://www.cancerimagingarchive.net) and the LIDC-IDRI consortium for the dataset
- [pylidc](https://github.com/notmatthancock/pylidc) for the LIDC annotation interface

---

*Built for M.Tech final project — Department of [Department Name], [University Name]*
