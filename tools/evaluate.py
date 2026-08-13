"""Evaluate generated videos against ground truth: PSNR, SSIM, LPIPS, FVD.

Predictions are matched to ground-truth clips by file stem. Ground truth can be
a prepared split directory (with videos.txt) or a plain directory of mp4s.

Example:
    python tools/evaluate.py --pred_dir outputs/pred --gt_root data/libero/test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dvg_wm.utils import read_video  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_dir", type=str, required=True)
    p.add_argument("--gt_root", type=str, required=True,
                   help="prepared split dir (with videos.txt) or a directory of mp4s")
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--skip_fvd", action="store_true")
    p.add_argument("--output", type=str, default=None, help="path for the metrics json")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def collect_pairs(pred_dir: Path, gt_root: Path):
    videos_txt = gt_root / "videos.txt"
    if videos_txt.exists():
        gt_paths = [gt_root / line.strip() for line in videos_txt.read_text().splitlines()
                    if line.strip()]
    else:
        gt_paths = sorted(gt_root.glob("*.mp4"))
    pairs = []
    for gt in gt_paths:
        pred = pred_dir / gt.name
        if pred.exists():
            pairs.append((pred, gt))
    if not pairs:
        raise FileNotFoundError(
            f"no prediction in {pred_dir} matches a ground-truth clip from {gt_root}"
        )
    print(f"Evaluating {len(pairs)} video pairs")
    return pairs


def resize_video(video: np.ndarray, height: int, width: int) -> np.ndarray:
    import cv2

    if video.shape[1] == height and video.shape[2] == width:
        return video
    return np.stack([cv2.resize(f, (width, height), interpolation=cv2.INTER_CUBIC)
                     for f in video])


def main():
    args = parse_args()
    pairs = collect_pairs(Path(args.pred_dir), Path(args.gt_root))

    import lpips

    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(args.device)

    fvd_eval = None
    if not args.skip_fvd:
        try:
            from cdfvd import fvd as cdfvd

            fvd_eval = cdfvd.cdfvd("i3d", n_real="full", n_fake="full", device=args.device)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] FVD disabled ({exc}); rerun with network access or --skip_fvd")

    psnr_all, ssim_all, lpips_all = [], [], []
    for pred_path, gt_path in tqdm(pairs, desc="metrics"):
        gt = read_video(str(gt_path), args.num_frames)
        pred = resize_video(read_video(str(pred_path), args.num_frames), *gt.shape[1:3])

        psnr_all.append(np.mean([
            peak_signal_noise_ratio(g, p, data_range=255) for g, p in zip(gt, pred)
        ]))
        ssim_all.append(np.mean([
            structural_similarity(g, p, data_range=255, channel_axis=2)
            for g, p in zip(gt, pred)
        ]))

        with torch.no_grad():
            g = torch.from_numpy(gt).to(args.device).float().permute(0, 3, 1, 2) / 127.5 - 1.0
            p = torch.from_numpy(pred).to(args.device).float().permute(0, 3, 1, 2) / 127.5 - 1.0
            dists = torch.cat([lpips_fn(g[i:i + 8], p[i:i + 8]).flatten()
                               for i in range(0, len(g), 8)])
        lpips_all.append(dists.mean().item())

        if fvd_eval is not None:
            gt224 = resize_video(gt, 224, 224)[None]
            pred224 = resize_video(pred, 224, 224)[None]
            fvd_eval.add_real_stats(gt224)
            fvd_eval.add_fake_stats(pred224)

    metrics = {
        "num_videos": len(pairs),
        "psnr": float(np.mean(psnr_all)),
        "ssim": float(np.mean(ssim_all)),
        "lpips": float(np.mean(lpips_all)),
    }
    if fvd_eval is not None:
        metrics["fvd"] = float(fvd_eval.compute_fvd_from_stats())

    print("\n===== DVG-WM evaluation =====")
    for k, v in metrics.items():
        print(f"{k:>12}: {v:.4f}" if isinstance(v, float) else f"{k:>12}: {v}")

    output = args.output or str(Path(args.pred_dir) / "metrics.json")
    Path(output).write_text(json.dumps(metrics, indent=2))
    print(f"saved to {output}")


if __name__ == "__main__":
    main()
