@echo off
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
:: ============================================================
::  Optimized Training Script
::  GPU   : NVIDIA RTX 4000 Ada Generation
::  VRAM  : 20 GB
::  CUDA  : 12.8
:: ============================================================

:: Activate venv
call D:\project\venv\Scripts\activate.bat

:: Create checkpoint directory
if not exist "D:\project\checkpoints" mkdir "D:\project\checkpoints"

:: Set checkpoint output directory (use backslashes for Windows commands)
set OPENAI_LOGDIR=D:\project\checkpoints

:: Change into the guided-diffusion directory so imports work
cd /d D:\project\guided-diffusion

:: Install the package in editable mode if not already done
pip install -e . -q

echo.
echo ============================================================
echo   Starting guided-diffusion training
echo   GPU    : NVIDIA RTX 4000 Ada Generation (20GB)
echo   Model  : 256x256 grayscale CT, 192 channels, 3 res blocks
echo   Batch  : 16 (microbatch 8)
echo   Steps  : 500,000
echo   Output : %OPENAI_LOGDIR%
echo ============================================================
echo.



set MODEL_FLAGS=--image_size 256 --num_channels 192 --num_res_blocks 3 --num_heads 4 --num_head_channels 64 --attention_resolutions 32,16,8 --learn_sigma True --resblock_updown True --use_scale_shift_norm True --use_fp16 True --use_new_attention_order True --dropout 0.1

set DIFFUSION_FLAGS=--diffusion_steps 1000 --noise_schedule cosine --rescale_learned_sigmas False

set TRAIN_FLAGS=--lr 1e-4 --batch_size 4 --microbatch 2 --lr_anneal_steps 500000 --save_interval 10000 --log_interval 100 --weight_decay 0.0
python scripts\image_train.py ^
  --data_dir D:\project\processed\train\images ^
  --resume_checkpoint "D:\project\checkpoints\model300000.pt" ^
  %MODEL_FLAGS% ^
  %DIFFUSION_FLAGS% ^
  %TRAIN_FLAGS%

echo.
echo Training finished. Checkpoints saved to: %OPENAI_LOGDIR%
pause