"""Generate videos with the trained DVG-WM (preview + refinement).

Single sample:
    python tools/predict.py \
        --preview_lora checkpoints/stage1_preview/checkpoint-10000 \
        --refine_ckpt checkpoints/stage2_refine/checkpoint-final/transformer \
        --image assets/example_frame.png \
        --prompt "put the bread into the gray bowl" \
        --output_dir outputs/demo

Batch over a prepared test split (uses frame 0 of each ground-truth clip as the
initial observation, for evaluation with tools/evaluate.py):
    python tools/predict.py ... --test_root data/libero/test --output_dir outputs/pred
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dvg_wm.pipeline_dvg_wm import DVGWMPipeline  # noqa: E402
from dvg_wm.utils import read_video, set_seed, write_video  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preview_model_path", type=str, default="zai-org/CogVideoX-5b-I2V")
    p.add_argument("--refine_model_path", type=str, default="zai-org/CogVideoX-2b")
    p.add_argument("--preview_lora", type=str, default=None,
                   help="directory with the stage-1 pytorch_lora_weights.safetensors")
    p.add_argument("--refine_ckpt", type=str, default=None,
                   help="stage-2 finetuned transformer directory")
    p.add_argument("--refine_lora", type=str, default=None,
                   help="stage-2 LoRA directory (if trained with --training_type lora)")
    # single-sample mode
    p.add_argument("--image", type=str, default=None)
    p.add_argument("--prompt", type=str, default=None)
    # batch mode
    p.add_argument("--test_root", type=str, default=None,
                   help="prepared split with videos.txt + prompt.txt")
    p.add_argument("--num_samples", type=int, default=None)
    p.add_argument("--output_dir", type=str, default="outputs/pred")
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--preview_height", type=int, default=256)
    p.add_argument("--preview_width", type=int, default=384)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--preview_steps", type=int, default=50)
    p.add_argument("--preview_guidance", type=float, default=6.0)
    p.add_argument("--refine_steps", type=int, default=4)
    p.add_argument("--refine_shift", type=float, default=2.5)
    p.add_argument("--refine_guidance", type=float, default=1.0)
    p.add_argument("--deg_index", type=int, default=675)
    p.add_argument("--save_preview", action="store_true")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.test_root is None and (args.image is None or args.prompt is None):
        p.error("either --test_root or both --image and --prompt are required")
    return args


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.refine_ckpt is None and args.refine_lora is None:
        print("[warn] --refine_ckpt not set: using the base CogVideoX-2b transformer, "
              "which was never trained for flow refinement.")

    pipe = DVGWMPipeline.from_pretrained(
        preview_model_path=args.preview_model_path,
        refine_model_path=args.refine_model_path,
        preview_lora_path=args.preview_lora,
        refine_transformer_path=args.refine_ckpt,
        refine_lora_path=args.refine_lora,
    )

    if args.test_root:
        root = Path(args.test_root)
        videos = [v for v in (root / "videos.txt").read_text().splitlines() if v.strip()]
        prompts = [p for p in (root / "prompt.txt").read_text().splitlines() if p.strip()]
        samples = list(zip(videos, prompts))[: args.num_samples]
        inputs = []
        for rel_path, prompt in samples:
            frame0 = read_video(str(root / rel_path), num_frames=1)[0]
            inputs.append((Image.fromarray(frame0), prompt, Path(rel_path).stem))
    else:
        inputs = [(Image.open(args.image).convert("RGB"), args.prompt, "sample")]

    for i, (image, prompt, name) in enumerate(inputs):
        set_seed(args.seed)
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        start = time.time()
        result = pipe(
            image=image,
            prompt=prompt,
            num_frames=args.num_frames,
            preview_height=args.preview_height,
            preview_width=args.preview_width,
            height=args.height,
            width=args.width,
            preview_steps=args.preview_steps,
            preview_guidance=args.preview_guidance,
            refine_steps=args.refine_steps,
            refine_shift=args.refine_shift,
            refine_guidance=args.refine_guidance,
            deg_index=args.deg_index,
            generator=generator,
            return_preview=args.save_preview,
        )
        elapsed = time.time() - start
        write_video(str(out_dir / f"{name}.mp4"), result["frames"], fps=args.fps)
        if args.save_preview:
            write_video(str(out_dir / f"{name}_preview.mp4"), result["preview_frames"], fps=args.fps)
        print(f"[{i + 1}/{len(inputs)}] {name}: {elapsed:.1f}s -> {out_dir / (name + '.mp4')}")


if __name__ == "__main__":
    main()
