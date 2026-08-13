"""Stage 1: low-resolution preview (dynamics) training.

LoRA-finetunes CogVideoX-5B-I2V at the preview resolution (256x384, 49 frames)
conditioned on the initial observation and the language instruction (Sec. 3.2).
The learnable positional embedding is discarded and the model runs on flexible
3D RoPE, so any resolution divisible by 16 works.

Example (single GPU):
    accelerate launch train/train_stage1_preview.py \
        --model_path zai-org/CogVideoX-5b-I2V \
        --data_root data/libero/train \
        --output_dir checkpoints/stage1_preview \
        --height 256 --width 384 --num_frames 49 \
        --batch_size 4 --max_train_steps 10000
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDDIMScheduler,
    CogVideoXImageToVideoPipeline,
    CogVideoXTransformer3DModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, T5EncoderModel

from dvg_wm.data import VideoTextDataset
from dvg_wm.models import (
    PREVIEW_LORA_TARGET_MODULES,
    disable_learned_positional_embeddings,
    prepare_rotary_positional_embeddings,
)

logger = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="zai-org/CogVideoX-5b-I2V")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="checkpoints/stage1_preview")
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--rank", type=int, default=128)
    # Keep lora_alpha == rank: diffusers' save_lora_weights does not persist the
    # alpha, and load_lora_weights assumes alpha == rank when it is absent.
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--text_dropout", type=float, default=0.1,
                   help="prompt dropout so classifier-free guidance stays calibrated")
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--max_train_steps", type=int, default=10000)
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=0.1)
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpointing_steps", type=int, default=2000)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report_to", type=str, default=None)
    args = p.parse_args()
    if (args.num_frames - 1) % 4 != 0:
        raise ValueError("--num_frames must satisfy (num_frames - 1) % 4 == 0")
    if args.height % 16 != 0 or args.width % 16 != 0:
        raise ValueError("--height/--width must be divisible by 16")
    return args


def collate_fn(samples):
    return {
        "videos": torch.stack([s["video"] for s in samples]),
        "first_frames": torch.stack([s["first_frame"] for s in samples]),
        "prompts": [s["prompt"] for s in samples],
    }


def encode_prompts(tokenizer, text_encoder, prompts, device, dtype, max_length=226):
    inputs = tokenizer(
        prompts, padding="max_length", max_length=max_length, truncation=True,
        add_special_tokens=True, return_tensors="pt",
    )
    with torch.no_grad():
        embeds = text_encoder(inputs.input_ids.to(device))[0]
    return embeds.to(dtype)


def main():
    args = parse_args()
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=ProjectConfiguration(project_dir=args.output_dir),
    )
    set_seed(args.seed, device_specific=True)
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    weight_dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float32
    device = accelerator.device

    # ------------------------------------------------------------------ models
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(
        args.model_path, subfolder="text_encoder", torch_dtype=weight_dtype
    ).to(device)
    vae = AutoencoderKLCogVideoX.from_pretrained(
        args.model_path, subfolder="vae", torch_dtype=weight_dtype
    ).to(device)
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        args.model_path, subfolder="transformer", torch_dtype=weight_dtype
    ).to(device)
    scheduler = CogVideoXDDIMScheduler.from_pretrained(args.model_path, subfolder="scheduler")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    transformer.requires_grad_(False)

    # Preview-stage surgery: RoPE-only positional encoding (Sec. 3.2).
    disable_learned_positional_embeddings(transformer)

    transformer.add_adapter(
        LoraConfig(
            r=args.rank,
            lora_alpha=args.lora_alpha,
            init_lora_weights=True,
            target_modules=PREVIEW_LORA_TARGET_MODULES,
        )
    )
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    # LoRA weights train in fp32 under bf16 autocast.
    cast_training_params([transformer], dtype=torch.float32)

    # ------------------------------------------------------------------- data
    dataset = VideoTextDataset(args.data_root, args.height, args.width, args.num_frames)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=args.num_workers, pin_memory=True,
    )

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.weight_decay,
    )
    lr_scheduler = get_scheduler(
        "constant_with_warmup", optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    transformer, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, dataloader, lr_scheduler
    )

    vae_scale_spatial = 2 ** (len(vae.config.block_out_channels) - 1)  # 8
    num_latent_frames = (args.num_frames - 1) // vae.config.temporal_compression_ratio + 1
    transformer_config = accelerator.unwrap_model(transformer).config
    rotary_emb = (
        prepare_rotary_positional_embeddings(
            args.height, args.width, num_latent_frames, transformer_config,
            vae_scale_spatial, device,
        )
        if transformer_config.use_rotary_positional_embeddings
        else None
    )
    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)

    if accelerator.is_main_process and args.report_to:
        accelerator.init_trackers("dvg-wm-stage1", config=vars(args))

    logger.info(f"Dataset: {len(dataset)} clips | steps: {args.max_train_steps}")
    progress = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    global_step = 0
    done = False

    def save_lora(step):
        if not accelerator.is_main_process:
            return
        save_dir = os.path.join(args.output_dir, f"checkpoint-{step}")
        lora_layers = get_peft_model_state_dict(accelerator.unwrap_model(transformer))
        CogVideoXImageToVideoPipeline.save_lora_weights(
            save_dir, transformer_lora_layers=lora_layers
        )
        logger.info(f"Saved LoRA weights to {save_dir}")

    while not done:
        for batch in dataloader:
            transformer.train()
            with accelerator.accumulate(transformer):
                videos = batch["videos"].to(device, dtype=weight_dtype)  # [B, C, T, H, W]
                images = batch["first_frames"].to(device, dtype=weight_dtype)  # [B, C, H, W]
                prompts = [
                    "" if torch.rand(()) < args.text_dropout else p
                    for p in batch["prompts"]
                ]
                prompt_embeds = encode_prompts(
                    tokenizer, text_encoder, prompts, device, weight_dtype
                )

                with torch.no_grad():
                    latent = vae.encode(videos).latent_dist.sample() * vae.config.scaling_factor
                    # Noise-augment the conditioning frame in pixel space, then encode.
                    images = images.unsqueeze(2)  # [B, C, 1, H, W]
                    sigma = torch.exp(
                        torch.normal(mean=-3.0, std=0.5, size=(images.shape[0],), device=device)
                    ).to(weight_dtype)
                    noisy_images = images + torch.randn_like(images) * sigma[:, None, None, None, None]
                    image_latents = (
                        vae.encode(noisy_images).latent_dist.sample() * vae.config.scaling_factor
                    )

                # [B, C, F, h, w] -> [B, F, C, h, w]
                latent = latent.permute(0, 2, 1, 3, 4)
                image_latents = image_latents.permute(0, 2, 1, 3, 4)
                # Zero-pad the image latent across frames: only frame 0 is conditioned.
                pad = latent.new_zeros(
                    (latent.shape[0], latent.shape[1] - 1, *latent.shape[2:])
                )
                image_latents = torch.cat([image_latents, pad], dim=1)

                batch_size = latent.shape[0]
                timesteps = torch.randint(
                    0, scheduler.config.num_train_timesteps, (batch_size,), device=device
                ).long()
                noise = torch.randn_like(latent)
                latent_noisy = scheduler.add_noise(latent, noise, timesteps)
                # Channel-concat conditioning (16 noisy video + 16 image channels).
                model_input = torch.cat([latent_noisy, image_latents], dim=2)

                model_pred = transformer(
                    hidden_states=model_input,
                    encoder_hidden_states=prompt_embeds,
                    timestep=timesteps,
                    image_rotary_emb=rotary_emb,
                    return_dict=False,
                )[0]

                # v-prediction -> x0, then SNR-weighted MSE (CogVideoX objective).
                x0_pred = scheduler.get_velocity(model_pred, latent_noisy, timesteps)
                weights = 1.0 / (1.0 - alphas_cumprod[timesteps])
                loss = torch.mean(
                    (weights.view(batch_size, 1, 1, 1, 1) * (x0_pred - latent) ** 2)
                    .reshape(batch_size, -1),
                )

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress.update(1)
                logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
                progress.set_postfix(**logs)
                if args.report_to:
                    accelerator.log(logs, step=global_step)
                if global_step % args.checkpointing_steps == 0:
                    save_lora(global_step)
                if global_step >= args.max_train_steps:
                    done = True
                    break

    accelerator.wait_for_everyone()
    save_lora(global_step)
    accelerator.end_training()


if __name__ == "__main__":
    main()
