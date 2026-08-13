#!/bin/bash
# Stage 2: flow-matching refinement finetuning of CogVideoX-2B.
# Paper setting: 480x720, 49 frames, latent degradation, 10 epochs, 8 GPUs.

MODEL_PATH=${MODEL_PATH:-"zai-org/CogVideoX-2b"}
DATA_ROOT=${DATA_ROOT:-"data/libero/train"}
OUTPUT_DIR=${OUTPUT_DIR:-"checkpoints/stage2_refine"}
NUM_GPUS=${NUM_GPUS:-8}

accelerate launch --num_processes "$NUM_GPUS" train/train_stage2_refine.py \
    --model_path "$MODEL_PATH" \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --height 480 --width 720 --num_frames 49 \
    --lr_height 256 --lr_width 384 \
    --deg_index_min 650 --deg_index_max 750 \
    --learning_rate 2e-5 \
    --batch_size 1 \
    --train_epochs 10 \
    --checkpointing_steps 2000 \
    --mixed_precision bf16 \
    "$@"
