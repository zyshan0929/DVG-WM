#!/bin/bash
# Video-quality metrics (PSNR / SSIM / LPIPS / FVD) on the test split.

python tools/evaluate.py \
    --pred_dir outputs/pred \
    --gt_root data/libero/test \
    "$@"
