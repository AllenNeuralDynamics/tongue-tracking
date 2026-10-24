"""Compare CPU/GPU decode with the same model, frames, ROI, and output.

uv run --extra gpu-decode python examples/benchmark_decode.py video.mp4 \
    --checkpoint checkpoints/unet/best.pth --roi 267,195,256,256 \
    --frames 4096 --output-dir /tmp/tt-decode-benchmark

Outputs JSON timings and per-frame mask disagreement. Decoder startup (including
TorchCodec's exact index scan) is reported separately. A small eager model warmup
is excluded; torch.compile is deliberately excluded from this decoder comparison.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from tongue_tracking.infer import _amp_dtype, get_transform, infer_video, load_model


def compare_masks(a: Path, b: Path, frames: int, height: int, width: int) -> dict:
    """Compare packed masks in bounded chunks, ignoring per-frame pad bits."""
    bytes_per_frame = (height * width + 7) // 8
    left = np.memmap(a, dtype=np.uint8, mode="r", shape=(frames, bytes_per_frame))
    right = np.memmap(b, dtype=np.uint8, mode="r", shape=(frames, bytes_per_frame))
    different_pixels = intersection = union = different_frames = 0
    for start in range(0, frames, 64):
        x = np.unpackbits(left[start : start + 64], axis=1)[:, : height * width]
        y = np.unpackbits(right[start : start + 64], axis=1)[:, : height * width]
        different_pixels += int((x != y).sum())
        different_frames += int(np.any(x != y, axis=1).sum())
        intersection += int((x & y).sum())
        union += int((x | y).sum())
    return {
        "different_pixel_fraction": different_pixels / (frames * height * width),
        "different_frames": different_frames,
        "mask_iou": intersection / union if union else 1.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--roi", required=True, help="x,y,w,h")
    parser.add_argument("--frames", type=int, default=4096)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument(
        "--cpu-cores",
        type=int,
        help="Restrict Linux CPU affinity to this many cores to simulate a small worker",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.frames < 1 or args.repeat < 1:
        parser.error("--frames and --repeat must be positive")
    if args.cpu_cores is not None:
        if args.cpu_cores < 1 or not hasattr(os, "sched_setaffinity"):
            parser.error("--cpu-cores requires Linux and a positive core count")
        cores = sorted(os.sched_getaffinity(0))[: args.cpu_cores]
        os.sched_setaffinity(0, cores)
        torch.set_num_threads(len(cores))
    if not torch.cuda.is_available():
        parser.error("CUDA access is required for this comparison")
    roi = dict(zip(("x", "y", "w", "h"), map(int, args.roi.split(",")), strict=True))
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    model, cfg = load_model(args.checkpoint, device)
    h, w = cfg["img_h"], cfg["img_w"]
    context = cfg.get("context_frames", 0)
    with torch.no_grad(), torch.autocast("cuda", dtype=_amp_dtype(device)):
        model(torch.zeros(args.batch_size, 1 + 2 * context, h, w, device=device))
    torch.cuda.synchronize()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "video": str(args.video),
        "checkpoint": str(args.checkpoint),
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "roi": roi,
        "context_frames": context,
        "batch_size": args.batch_size,
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "start_frame": args.start_frame,
        "requested_frames": args.frames,
        "runs": [],
    }
    paths = {}
    for repeat in range(args.repeat):
        # Alternate order to reduce filesystem-cache and thermal ordering bias.
        order = (
            ("opencv", "torchcodec") if repeat % 2 == 0 else ("torchcodec", "opencv")
        )
        for backend in order:
            output = args.output_dir / f"{backend}-{repeat}.bin"
            paths[backend] = output
            start = time.perf_counter()
            timing = infer_video(
                model,
                args.video,
                None,
                get_transform(h, w),
                device,
                0.5,
                roi,
                masks_output=output,
                batch_size=args.batch_size,
                context_frames=context,
                start_frame=args.start_frame,
                end_frame=args.start_frame + args.frames,
                decoder=backend,
            )
            timing["wall_seconds"] = time.perf_counter() - start
            summary["runs"].append({"decoder": backend, "repeat": repeat, **timing})
        counts = [r["frames"] for r in summary["runs"][-2:]]
        if counts[0] != counts[1]:
            raise RuntimeError(f"Decoder frame counts differ: {counts}")
        summary.setdefault("parity", []).append(
            compare_masks(
                paths["opencv"], paths["torchcodec"], counts[0], roi["h"], roi["w"]
            )
        )
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
