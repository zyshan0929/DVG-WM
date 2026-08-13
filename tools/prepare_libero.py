"""Convert LIBERO HDF5 demonstrations into DVG-WM training clips.

For every task file we read the agent-view frames and the language instruction,
remove no-op (dummy) steps, uniformly resample each demonstration to a fixed
number of frames, resize, and export one mp4 clip per demonstration in the
CogVideoX finetune format (videos/ + prompt.txt + videos.txt). Tasks are split
8:2 into train/test so test instructions are unseen during training.

Example:
    python tools/prepare_libero.py \
        --libero_dir /path/to/LIBERO/libero/datasets \
        --suites libero_spatial libero_object libero_goal libero_10 \
        --output_dir data/libero
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import h5py
import numpy as np
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dvg_wm.utils import write_video  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--libero_dir", type=str, required=True,
                   help="directory containing the LIBERO suite folders with *_demo.hdf5 files")
    p.add_argument("--suites", type=str, nargs="+",
                   default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--output_dir", type=str, default="data/libero")
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--image_key", type=str, default="agentview_rgb")
    p.add_argument("--max_demos_per_task", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def remove_noop_steps(actions: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Indices of steps that actually move the robot (drop dummy steps).

    Frame 0 is always kept: it is the initial observation the world model
    conditions on.
    """
    moves = np.abs(actions[:, :6]).max(axis=1) > eps
    gripper = np.zeros_like(moves)
    gripper[1:] = actions[1:, 6] != actions[:-1, 6]
    keep = moves | gripper
    keep[0] = True
    return np.where(keep)[0]


def export_task(h5_path: Path, out_video_dir: Path, args) -> list[tuple[str, str]]:
    """Export all demos of one task file. Returns (relative_path, prompt) pairs."""
    entries = []
    with h5py.File(h5_path, "r") as f:
        data = f["data"]
        prompt = json.loads(data.attrs["problem_info"])["language_instruction"]
        demo_keys = sorted(data.keys(), key=lambda k: int(k.split("_")[1]))
        if args.max_demos_per_task:
            demo_keys = demo_keys[: args.max_demos_per_task]
        for key in demo_keys:
            demo = data[key]
            frames = demo[f"obs/{args.image_key}"][:]  # [T, H, W, 3] uint8
            keep = remove_noop_steps(demo["actions"][:])
            if len(keep) < args.num_frames:
                continue  # discard too-short trajectories
            frames = frames[keep]
            # LIBERO stores frames with OpenGL convention (vertically flipped).
            frames = frames[:, ::-1]
            indices = np.linspace(0, len(frames) - 1, args.num_frames).round().astype(int)
            frames = np.stack([
                cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_CUBIC)
                for frame in frames[indices]
            ])
            name = f"{h5_path.stem.removesuffix('_demo')}__{key}.mp4"
            write_video(str(out_video_dir / name), frames, fps=args.fps)
            entries.append((f"videos/{name}", prompt))
    return entries


def main():
    args = parse_args()
    random.seed(args.seed)

    task_files = []
    for suite in args.suites:
        suite_dir = Path(args.libero_dir) / suite
        files = sorted(suite_dir.glob("*.hdf5"))
        if not files:
            print(f"[warn] no hdf5 files under {suite_dir}, skipping")
        task_files += files
    if not task_files:
        raise FileNotFoundError("no LIBERO task files found")

    # Task-level 8:2 split so test-time instructions are unseen.
    random.shuffle(task_files)
    n_train = max(1, round(len(task_files) * args.train_ratio))
    if len(task_files) > 1:
        n_train = min(n_train, len(task_files) - 1)
    splits = {"train": task_files[:n_train], "test": task_files[n_train:]}

    meta = {"num_frames": args.num_frames, "height": args.height, "width": args.width}
    for split, files in splits.items():
        out_dir = Path(args.output_dir) / split
        video_dir = out_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for h5_path in tqdm(files, desc=f"{split} tasks"):
            entries += export_task(h5_path, video_dir, args)
        (out_dir / "videos.txt").write_text("\n".join(e[0] for e in entries) + "\n")
        (out_dir / "prompt.txt").write_text("\n".join(e[1] for e in entries) + "\n")
        meta[split] = {"tasks": [f.stem for f in files], "num_clips": len(entries)}
        print(f"{split}: {len(files)} tasks -> {len(entries)} clips at {out_dir}")

    (Path(args.output_dir) / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
