"""Preview-stage model surgery (Sec. 3.2).

DVG-WM adapts CogVideoX-5B-I2V to the low preview resolution by discarding the
learnable positional embedding (which is tied to 480x720) and relying on the
flexible 3D rotary positional embedding alone. LoRA (rank 128) is applied to
the attention, FFN, and adaptive-LayerNorm projections.
"""

import torch
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from diffusers.pipelines.cogvideo.pipeline_cogvideox import get_resize_crop_region_for_grid

# Attention, FFN, and the AdaLN modulation projections of every CogVideoX block.
PREVIEW_LORA_TARGET_MODULES = [
    "to_q", "to_k", "to_v", "to_out.0",          # attention
    "ff.net.0.proj", "ff.net.2",                 # FFN
    "norm1.linear", "norm2.linear",              # adaptive LayerNorm
]


def disable_learned_positional_embeddings(transformer):
    """Drop the learned positional embedding so the DiT runs on 3D RoPE alone.

    CogVideoX-5B-I2V ships a learned positional embedding sized for 480x720x49
    and hard-errors at any other resolution. The preview stage runs at 256x384,
    so we disable it (the paper discards it for the same reason).
    """
    transformer.patch_embed.use_learned_positional_embeddings = False
    transformer.config.use_learned_positional_embeddings = False
    return transformer


def prepare_rotary_positional_embeddings(
    height: int,
    width: int,
    num_latent_frames: int,
    transformer_config,
    vae_scale_factor_spatial: int = 8,
    device: torch.device | str = "cuda",
):
    """3D RoPE for an arbitrary resolution, matching the CogVideoX pipeline
    convention (linspace grid over the pretrained base grid)."""
    patch = transformer_config.patch_size
    grid_height = height // (vae_scale_factor_spatial * patch)
    grid_width = width // (vae_scale_factor_spatial * patch)
    base_height = transformer_config.sample_height // patch
    base_width = transformer_config.sample_width // patch

    grid_crops_coords = get_resize_crop_region_for_grid(
        (grid_height, grid_width), base_width, base_height
    )
    freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
        embed_dim=transformer_config.attention_head_dim,
        crops_coords=grid_crops_coords,
        grid_size=(grid_height, grid_width),
        temporal_size=num_latent_frames,
    )
    return freqs_cos.to(device), freqs_sin.to(device)
