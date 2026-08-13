"""DVG-WM inference pipeline: low-resolution dynamics preview followed by
few-step flow-matching refinement (Fig. 2 of the paper).

    1. Preview:  CogVideoX-5B-I2V (+ preview LoRA) generates the LR dynamics
                 z_lr conditioned on the initial frame and the instruction.
    2. Cascade:  z_lr is linearly upsampled to the HR latent size and perturbed
                 by latent degradation:  z_0 = alpha_s * Up(z_lr) + beta_s * eps.
    3. Refine:   K Euler steps of the learned velocity field map z_0 to the
                 high-resolution latent z_hr, which the 3D VAE decodes.
"""

import numpy as np
import torch
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXImageToVideoPipeline,
    CogVideoXTransformer3DModel,
)
from PIL import Image

from dvg_wm.models import disable_learned_positional_embeddings
from dvg_wm.utils import (
    degrade_latent,
    refine_time_grid,
    tau_to_timestep,
    tensor_to_video,
    upsample_latent,
)


class DVGWMPipeline:
    def __init__(self, preview_pipe, refine_transformer, refine_vae, device="cuda"):
        self.preview_pipe = preview_pipe
        self.refine_transformer = refine_transformer
        self.refine_vae = refine_vae
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        preview_model_path: str = "zai-org/CogVideoX-5b-I2V",
        refine_model_path: str = "zai-org/CogVideoX-2b",
        preview_lora_path: str | None = None,
        refine_transformer_path: str | None = None,
        refine_lora_path: str | None = None,
        torch_dtype=torch.bfloat16,
        device: str = "cuda",
    ):
        preview_pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            preview_model_path, torch_dtype=torch_dtype
        )
        disable_learned_positional_embeddings(preview_pipe.transformer)
        if preview_lora_path is not None:
            preview_pipe.load_lora_weights(preview_lora_path)
        preview_pipe.to(device)

        refine_transformer = CogVideoXTransformer3DModel.from_pretrained(
            refine_transformer_path or refine_model_path,
            subfolder=None if refine_transformer_path else "transformer",
            torch_dtype=torch_dtype,
        ).to(device)
        if refine_lora_path is not None:
            refine_transformer.load_lora_adapter(refine_lora_path, prefix="transformer")
        refine_transformer.eval()

        refine_vae = AutoencoderKLCogVideoX.from_pretrained(
            refine_model_path, subfolder="vae", torch_dtype=torch_dtype
        ).to(device)
        refine_vae.eval()

        return cls(preview_pipe, refine_transformer, refine_vae, device)

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image,
        prompt: str,
        num_frames: int = 49,
        preview_height: int = 256,
        preview_width: int = 384,
        height: int = 480,
        width: int = 720,
        preview_steps: int = 50,
        preview_guidance: float = 6.0,
        refine_steps: int = 4,
        refine_shift: float = 2.5,
        refine_guidance: float = 1.0,
        deg_index: int = 675,
        first_frame_cond: bool = True,
        generator: torch.Generator | None = None,
        return_preview: bool = False,
    ):
        if (num_frames - 1) % 4 != 0:
            raise ValueError("num_frames must satisfy (num_frames - 1) % 4 == 0")
        dtype = self.refine_transformer.dtype
        vae1 = self.preview_pipe.vae
        vae2 = self.refine_vae
        vae_scale = 2 ** (len(vae2.config.block_out_channels) - 1)

        # ------------------------------------------------- 1. preview (LR dynamics)
        z_lr = self.preview_pipe(
            image=image,
            prompt=prompt,
            height=preview_height,
            width=preview_width,
            num_frames=num_frames,
            num_inference_steps=preview_steps,
            guidance_scale=preview_guidance,
            generator=generator,
            output_type="latent",
        ).frames  # [B, F, C, h_lr, w_lr], scaled by the preview VAE factor

        z_lr = z_lr.permute(0, 2, 1, 3, 4)  # [B, C, F, h_lr, w_lr]
        preview_frames = None
        if return_preview:
            preview_frames = tensor_to_video(
                vae1.decode(z_lr.to(vae1.dtype) / vae1.config.scaling_factor).sample
            )

        # ------------------------------------------- 2. cascade into the HR latent
        # The two stages use the same 3D VAE with different scaling conventions.
        z_lr = z_lr * (vae2.config.scaling_factor / vae1.config.scaling_factor)
        z = upsample_latent(z_lr, height // vae_scale, width // vae_scale)  # Up(z_lr)
        z = degrade_latent(z.to(dtype), deg_index, generator=generator)  # + latent noise

        if first_frame_cond:
            # Anchor frame 0 to the clean high-resolution initial observation.
            # Encode untiled, exactly as during stage-2 training.
            vae2.disable_tiling()
            frame0 = torch.from_numpy(
                np.array(image.convert("RGB").resize((width, height), Image.BICUBIC))
            )
            frame0 = (frame0.float() / 127.5 - 1.0).permute(2, 0, 1)[None, :, None]
            frame0_latent = (
                vae2.encode(frame0.to(self.device, dtype)).latent_dist.sample(generator)
                * vae2.config.scaling_factor
            )
            z[:, :, :1] = frame0_latent

        # ------------------------------------- 3. K Euler steps of flow refinement
        do_cfg = refine_guidance > 1.0
        prompt_embeds, negative_embeds = self.preview_pipe.encode_prompt(
            prompt,
            negative_prompt="",
            do_classifier_free_guidance=do_cfg,
            num_videos_per_prompt=1,
            device=self.device,
            dtype=dtype,
        )
        if do_cfg:
            prompt_embeds = torch.cat([negative_embeds, prompt_embeds], dim=0)

        grid = refine_time_grid(refine_steps, refine_shift)
        for k in range(refine_steps):
            tau, dt = grid[k], grid[k + 1] - grid[k]
            z_in = torch.cat([z] * 2) if do_cfg else z
            timestep = tau_to_timestep(
                torch.full((z_in.shape[0],), float(tau), device=self.device)
            )
            v = self.refine_transformer(
                hidden_states=z_in.permute(0, 2, 1, 3, 4),
                encoder_hidden_states=prompt_embeds,
                timestep=timestep,
                return_dict=False,
            )[0].permute(0, 2, 1, 3, 4)
            if do_cfg:
                v_uncond, v_cond = v.chunk(2)
                v = v_uncond + refine_guidance * (v_cond - v_uncond)
            z = z + dt * v

        vae2.enable_tiling()  # tiled decode keeps HR memory bounded
        frames = tensor_to_video(
            vae2.decode(z.to(vae2.dtype) / vae2.config.scaling_factor).sample
        )
        return {"frames": frames, "preview_frames": preview_frames}
