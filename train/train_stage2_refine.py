"""Stage 2: high-resolution refinement training (Sec. 3.3, Appendix A).

Finetunes CogVideoX-2B into a flow-matching refiner that maps degraded
low-resolution latents directly to high-resolution video latents:

    training pair:  z_hr  = E(x_hr)
                    z_deg = E(Deg_pix(x_hr))                       (Eq. A.1-A.2)
                    z~lr  = alpha_s * z_deg + beta_s * eps          (Eq. A.3, latent degradation)
    flow path:      z_tau = (1 - tau) * z~lr + tau * z_hr,  tau ~ U(0, 1)
    objective:      || v_theta(z_tau, tau | c) - (z_hr - z~lr) ||^2 (Eq. A.7)

Example (8 GPUs):
    accelerate launch --num_processes 8 train/train_stage2_refine.py \
        --model_path zai-org/CogVideoX-2b \
        --data_root data/libero/train \
        --output_dir checkpoints/stage2_refine \
        --height 480 --width 720 --num_frames 49 \
        --batch_size 1 --train_epochs 10
"""

import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, T5EncoderModel

from dvg_wm.data import VideoTextDataset
from dvg_wm.utils import degrade_latent, pixel_degrade, tau_to_timestep

logger = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="zai-org/CogVideoX-2b")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="checkpoints/stage2_refine")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--lr_height", type=int, default=256,
                   help="preview resolution used by Deg_pix")
    p.add_argument("--lr_width", type=int, default=384)
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--deg_index_min", type=int, default=650,
                   help="latent degradation strength range (0=clean, 999=pure noise)")
    p.add_argument("--deg_index_max", type=int, default=750)
    p.add_argument("--first_frame_cond", action=argparse.BooleanOptionalAction, default=True,
                   help="anchor frame 0 of the degraded latent to the clean initial observation")
    p.add_argument("--text_dropout", type=float, default=0.1)
    p.add_argument("--training_type", type=str, default="sft", choices=["sft", "lora"])
    p.add_argument("--rank", type=int, default=128)
    # Keep lora_alpha == rank (diffusers LoRA serialization drops the alpha).
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--train_epochs", type=int, default=10)
    p.add_argument("--max_train_steps", type=int, default=None)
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
    return args


def collate_fn(samples):
    return {
        "videos": torch.stack([s["video"] for s in samples]),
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
    set_seed(args.seed + accelerator.process_index)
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
        args.model_path, subfolder="transformer",
        torch_dtype=torch.float32 if args.training_type == "sft" else weight_dtype,
    ).to(device)

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)

    if args.training_type == "lora":
        from peft import LoraConfig

        transformer.requires_grad_(False)
        transformer.add_adapter(
            LoraConfig(
                r=args.rank, lora_alpha=args.lora_alpha, init_lora_weights=True,
                target_modules=["to_q", "to_k", "to_v", "to_out.0",
                                "ff.net.0.proj", "ff.net.2"],
            )
        )
        cast_training_params([transformer], dtype=torch.float32)
    else:
        transformer.requires_grad_(True)

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    # ------------------------------------------------------------------- data
    dataset = VideoTextDataset(args.data_root, args.height, args.width, args.num_frames)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Per-process steps: the dataloader is sharded across ranks by prepare().
    steps_per_epoch = math.ceil(
        len(dataset) / (args.batch_size * accelerator.num_processes)
        / args.gradient_accumulation_steps
    )
    max_train_steps = args.max_train_steps or steps_per_epoch * args.train_epochs

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.weight_decay,
    )
    lr_scheduler = get_scheduler(
        "constant_with_warmup", optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=max_train_steps * accelerator.num_processes,
    )

    transformer, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, dataloader, lr_scheduler
    )

    scaling_factor = vae.config.scaling_factor

    if accelerator.is_main_process and args.report_to:
        accelerator.init_trackers("dvg-wm-stage2", config=vars(args))

    logger.info(
        f"Dataset: {len(dataset)} clips | steps: {max_train_steps} "
        f"({args.train_epochs} epochs x {steps_per_epoch} steps)"
    )
    progress = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process)
    global_step = 0
    done = False

    def save_checkpoint(step):
        accelerator.wait_for_everyone()
        if not accelerator.is_main_process:
            return
        save_dir = os.path.join(args.output_dir, f"checkpoint-{step}")
        unwrapped = accelerator.unwrap_model(transformer)
        if args.training_type == "lora":
            from peft.utils import get_peft_model_state_dict
            from diffusers import CogVideoXPipeline

            CogVideoXPipeline.save_lora_weights(
                save_dir, transformer_lora_layers=get_peft_model_state_dict(unwrapped)
            )
        else:
            unwrapped.save_pretrained(
                os.path.join(save_dir, "transformer"), safe_serialization=True
            )
        logger.info(f"Saved checkpoint to {save_dir}")

    while not done:
        for batch in dataloader:
            transformer.train()
            with accelerator.accumulate(transformer):
                videos = batch["videos"].to(device, dtype=weight_dtype)  # [B, C, T, H, W]
                batch_size = videos.shape[0]

                prompts = [
                    "" if torch.rand(()) < args.text_dropout else p
                    for p in batch["prompts"]
                ]
                prompt_embeds = encode_prompts(
                    tokenizer, text_encoder, prompts, device, weight_dtype
                )

                with torch.no_grad():
                    z_hr = vae.encode(videos).latent_dist.sample() * scaling_factor
                    # Pixel degradation (Eq. A.1): lose high-frequency detail.
                    deg_videos = pixel_degrade(videos, args.lr_height, args.lr_width)
                    z_deg = vae.encode(deg_videos).latent_dist.sample() * scaling_factor

                # Latent degradation (Eq. A.3): break the tight pixel correlation.
                deg_index = torch.randint(
                    args.deg_index_min, args.deg_index_max + 1, (batch_size,), device=device
                )
                z_lr = degrade_latent(z_deg, deg_index)
                if args.first_frame_cond:
                    # Condition on the clean initial observation x_0.
                    z_lr[:, :, :1] = z_hr[:, :, :1]

                # Linear interpolation path (Eq. A.5) and velocity target (Eq. A.6).
                tau = torch.rand(batch_size, device=device, dtype=torch.float32)
                tau_b = tau.view(batch_size, 1, 1, 1, 1)
                z_tau = ((1.0 - tau_b) * z_lr + tau_b * z_hr).to(weight_dtype)
                target = (z_hr - z_lr).permute(0, 2, 1, 3, 4)  # [B, F, C, h, w]

                timesteps = tau_to_timestep(tau)  # noisiest at tau=0
                model_pred = transformer(
                    hidden_states=z_tau.permute(0, 2, 1, 3, 4),
                    encoder_hidden_states=prompt_embeds,
                    timestep=timesteps,
                    return_dict=False,
                )[0]

                loss = F.mse_loss(model_pred.float(), target.float())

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
                    save_checkpoint(global_step)
                if global_step >= max_train_steps:
                    done = True
                    break

    accelerator.wait_for_everyone()
    save_checkpoint(global_step)
    accelerator.end_training()


if __name__ == "__main__":
    main()
