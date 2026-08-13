"""Shared utilities: video I/O, latent operations, and the latent degradation
mechanism of DVG-WM (Sec. 3.3 / Appendix A of the paper)."""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Latent degradation (Appendix A)
# ---------------------------------------------------------------------------

def zero_snr_alphas_cumprod_sqrt(
    num_steps: int = 1000,
    linear_start: float = 0.00085,
    linear_end: float = 0.0120,
) -> torch.Tensor:
    """sqrt(alpha_cumprod) table of a zero-terminal-SNR DDPM schedule.

    This is the schedule CogVideoX / FlashVideo are trained with. Index 0 is
    the cleanest level and index ``num_steps - 1`` is pure noise. We use it to
    parameterize the degradation strength ``s`` as an integer index so that
    alpha_s^2 + beta_s^2 = 1 holds by construction.
    """
    betas = torch.linspace(linear_start**0.5, linear_end**0.5, num_steps, dtype=torch.float64) ** 2
    alphas_cumprod_sqrt = torch.cumprod(1.0 - betas, dim=0).sqrt()
    # Rescale to zero terminal SNR (Lin et al., 2024).
    first, last = alphas_cumprod_sqrt[0].clone(), alphas_cumprod_sqrt[-1].clone()
    alphas_cumprod_sqrt -= last
    alphas_cumprod_sqrt *= first / (first - last)
    return alphas_cumprod_sqrt.float()


_DEG_TABLE = zero_snr_alphas_cumprod_sqrt()


def degradation_coeffs(deg_index: torch.Tensor | int):
    """Return (alpha_s, beta_s) for a degradation index in [0, 999].

    alpha_s = sqrt(alpha_cumprod)[idx], beta_s = sqrt(1 - alpha_s^2).
    The DVG-WM default at inference is idx=675 (alpha_s ~= 0.264); during
    training the index is sampled uniformly from [650, 750].
    """
    idx = torch.as_tensor(deg_index, dtype=torch.long)
    alpha = _DEG_TABLE.to(idx.device)[idx]
    beta = (1.0 - alpha**2).clamp(min=0).sqrt()
    return alpha, beta


def degrade_latent(latent: torch.Tensor, deg_index: torch.Tensor | int, generator=None):
    """z_tilde = alpha_s * z + beta_s * eps with alpha_s^2 + beta_s^2 = 1 (Eq. A.3)."""
    alpha, beta = degradation_coeffs(deg_index)
    while alpha.dim() < latent.dim():
        alpha = alpha.unsqueeze(-1)
        beta = beta.unsqueeze(-1)
    noise = torch.randn(latent.shape, generator=generator, device=latent.device, dtype=latent.dtype)
    return alpha.to(latent) * latent + beta.to(latent) * noise


def upsample_latent(latent: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Linearly upsample a video latent [B, C, T, h, w] to (height, width) (Eq. A.8).

    Spatial-only trilinear interpolation; the temporal length already matches
    between the preview and refinement stages.
    """
    return F.interpolate(
        latent.float(),
        size=(latent.shape[2], height, width),
        mode="trilinear",
        align_corners=False,
    ).to(latent.dtype)


def pixel_degrade(video: torch.Tensor, lr_height: int, lr_width: int) -> torch.Tensor:
    """Deg_pix (Eq. A.1): bilinear downsample to the preview resolution and back.

    ``video``: [B, C, T, H, W] in [-1, 1]. Returns the same shape.
    """
    b, c, t, h, w = video.shape
    frames = video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    frames = F.interpolate(frames, size=(lr_height, lr_width), mode="bilinear",
                           align_corners=False, antialias=True)
    frames = F.interpolate(frames, size=(h, w), mode="bilinear", align_corners=False)
    return frames.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


# ---------------------------------------------------------------------------
# Flow-matching time grid (Sec. 3.3)
# ---------------------------------------------------------------------------

def refine_time_grid(num_steps: int, shift: float = 2.5) -> torch.Tensor:
    """Discretized interpolation steps tau_0..tau_K in [0, 1] for Euler refinement.

    A timestep shift (as in FlashVideo) front-loads steps near the degraded
    latent where most of the correction happens. shift=1.0 gives a uniform grid.
    """
    t = torch.linspace(0.0, 1.0, num_steps + 1)
    if shift != 1.0:
        t = 1.0 - shift * (1.0 - t) / (1.0 + (shift - 1.0) * (1.0 - t))
    return t


def tau_to_timestep(tau: torch.Tensor, num_train_timesteps: int = 1000) -> torch.Tensor:
    """Map flow time tau in [0, 1] to the DiT's timestep conditioning.

    tau=0 (degraded latent) maps to the noisiest timestep, tau=1 (clean HR
    latent) to timestep 0, matching the pretrained diffusion prior.
    """
    return (1.0 - tau) * num_train_timesteps


# ---------------------------------------------------------------------------
# Video I/O
# ---------------------------------------------------------------------------

def read_video(path: str, num_frames: int | None = None) -> np.ndarray:
    """Read a video as uint8 [T, H, W, 3]. Optionally uniformly resample frames."""
    import decord

    reader = decord.VideoReader(path)
    total = len(reader)
    if num_frames is None or num_frames == total:
        indices = np.arange(total)
    else:
        indices = np.linspace(0, total - 1, num_frames).round().astype(int)
    return reader.get_batch(indices).asnumpy()


def write_video(path: str, frames: np.ndarray, fps: int = 8):
    """Write uint8 [T, H, W, 3] frames to an mp4 file."""
    import imageio

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=9,
                            pixelformat="yuv420p", macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def video_to_tensor(frames: np.ndarray, height: int, width: int) -> torch.Tensor:
    """uint8 [T, H, W, 3] -> float [C, T, height, width] in [-1, 1]."""
    video = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255.0  # T C H W
    if video.shape[-2:] != (height, width):
        video = F.interpolate(video, size=(height, width), mode="bilinear",
                              align_corners=False, antialias=True)
    return (video * 2.0 - 1.0).permute(1, 0, 2, 3).contiguous()


def tensor_to_video(video: torch.Tensor) -> np.ndarray:
    """float [B, C, T, H, W] or [C, T, H, W] in [-1, 1] -> uint8 [T, H, W, 3]."""
    if video.dim() == 5:
        video = video[0]
    video = ((video.float().clamp(-1, 1) + 1.0) / 2.0 * 255.0).round()
    return video.permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
