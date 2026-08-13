#!/bin/bash
# End-to-end inference: LR preview (50 NFEs) + HR refinement (4 NFEs).

python tools/predict.py \
    --preview_lora checkpoints/stage1_preview/checkpoint-10000 \
    --refine_ckpt "$(ls -d checkpoints/stage2_refine/checkpoint-*/transformer | sort -t- -k2 -V | tail -1)" \
    --test_root data/libero/test \
    --output_dir outputs/pred \
    --save_preview \
    "$@"
