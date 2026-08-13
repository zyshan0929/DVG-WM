#!/bin/bash
# Stage 1: preview (dynamics) LoRA finetuning of CogVideoX-5B-I2V.
# Paper setting: 256x384, 49 frames, LoRA rank 128, batch 4, 10k iters, 1 GPU.

MODEL_PATH=${MODEL_PATH:-"zai-org/CogVideoX-5b-I2V"}
DATA_ROOT=${DATA_ROOT:-"data/libero/train"}
OUTPUT_DIR=${OUTPUT_DIR:-"checkpoints/stage1_preview"}

accelerate launch --num_processes 1 train/train_stage1_preview.py \
    --model_path "$MODEL_PATH" \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --height 256 --width 384 --num_frames 49 \
    --rank 128 --lora_alpha 128 \
    --learning_rate 1e-4 \
    --batch_size 4 \
    --max_train_steps 10000 \
    --checkpointing_steps 2000 \
    --mixed_precision bf16 \
    "$@"
