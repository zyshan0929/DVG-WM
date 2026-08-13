"""Video-text dataset in the CogVideoX finetune format.

Expected layout (produced by ``tools/prepare_libero.py``):

    <root>/
    ├── prompt.txt   # one caption per line
    ├── videos.txt   # one video path per line, relative to <root>
    └── videos/      # .mp4 clips

Each sample returns the full clip uniformly resampled to ``num_frames`` frames
at the requested resolution, together with its language instruction.
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from dvg_wm.utils import read_video, video_to_tensor


class VideoTextDataset(Dataset):
    def __init__(self, root: str, height: int, width: int, num_frames: int = 49):
        self.root = Path(root)
        self.height = height
        self.width = width
        self.num_frames = num_frames

        prompts = (self.root / "prompt.txt").read_text().splitlines()
        videos = (self.root / "videos.txt").read_text().splitlines()
        if len(prompts) != len(videos):
            raise ValueError(
                f"prompt.txt has {len(prompts)} lines but videos.txt has {len(videos)}"
            )
        # Filter jointly so blank lines never shift the prompt<->video pairing.
        pairs = [(v.strip(), p.strip()) for v, p in zip(videos, prompts) if v.strip()]
        self.videos = [self.root / v for v, _ in pairs]
        self.prompts = [p for _, p in pairs]
        missing = [v for v in self.videos if not v.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} videos missing, e.g. {missing[0]}")

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, index):
        frames = read_video(str(self.videos[index]), self.num_frames)
        video = video_to_tensor(frames, self.height, self.width)  # [C, T, H, W] in [-1, 1]
        return {
            "video": video,
            "first_frame": video[:, 0],  # [C, H, W]
            "prompt": self.prompts[index],
            "name": self.videos[index].stem,
        }
