"""
Run inference with a trained U-Net.

Modes
-----
  # Overlay predictions on the full video (ROI applied automatically if roi.json exists):
  uv run tt-infer --video cropped.mp4

  # Save binary mask PNGs for all labeled frames:
  uv run tt-infer --frames

  # Both at once:
  uv run tt-infer --video cropped.mp4 --frames
"""

import argparse
from pathlib import Path
from typing import Optional

import albumentations as A
import cv2
import numpy as np
import torch
from torch import nn
from albumentations.pytorch import ToTensorV2
from PIL import Image
from tqdm import tqdm

from .roi import load_roi, crop_to_roi, ROI_DEFAULT_PATH
from .unet import build_model

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model(checkpoint: Path, device: torch.device) -> tuple[nn.Module, dict]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})
    model_name = cfg.get("model", "unet")
    model = build_model(model_name)
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    print(f"Loaded {model_name} checkpoint: {checkpoint}  (epoch {ckpt.get('epoch', '?')+1})")
    return model, cfg


def get_transform(img_h: int, img_w: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_h, img_w),
        A.Normalize(mean=_MEAN, std=_STD),
        ToTensorV2(),
    ])


# ── Prediction helpers ─────────────────────────────────────────────────────────

@torch.no_grad()
def predict(
    model: nn.Module,
    image_rgb: np.ndarray,
    transform: A.Compose,
    device: torch.device,
    threshold: float = 0.5,
    roi: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run model on one frame.

    Returns:
        crop_rgb:    The (possibly ROI-cropped) image region that was fed to the model.
        mask:        Binary mask (uint8, 0/1) at the size of crop_rgb.
        confidence:  Float32 confidence map (0.0-1.0) at the size of crop_rgb.
    """
    crop = crop_to_roi(image_rgb, roi) if roi is not None else image_rgb
    crop_h, crop_w = crop.shape[:2]
    tensor = transform(image=crop)["image"].unsqueeze(0).to(device)
    logit = model(tensor)
    prob = torch.sigmoid(logit).squeeze().cpu().numpy()
    prob = cv2.resize(prob, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
    confidence = prob.astype(np.float32)
    mask = (prob > threshold).astype(np.uint8)
    return crop, mask, confidence


def overlay(image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = image_bgr.copy()
    colour = np.array([50, 50, 220], dtype=np.float32)  # BGR: red
    fg = mask == 1
    out[fg] = (
        (1 - alpha) * out[fg].astype(np.float32) + alpha * colour
    ).clip(0, 255).astype(np.uint8)
    return out


def _embed_roi(full_frame: np.ndarray, roi_overlay: np.ndarray, roi: dict) -> np.ndarray:
    """Place the overlaid ROI crop back into the full frame for video output."""
    out = full_frame.copy()
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    out[y : y + h, x : x + w] = cv2.resize(
        roi_overlay, (w, h), interpolation=cv2.INTER_LINEAR
    )
    # Draw a border around the ROI so it's easy to see
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1)
    return out


# ── Inference modes ────────────────────────────────────────────────────────────

def infer_video(
    model: nn.Module,
    video_path: Path,
    output_path: Path,
    transform: A.Compose,
    device: torch.device,
    threshold: float,
    roi: Optional[dict],
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (vid_w, vid_h))

    for _ in tqdm(range(total), desc="Video inference"):
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        crop_rgb, mask, _ = predict(model, rgb, transform, device, threshold, roi)

        if roi is not None:
            # Overlay only inside the ROI, show the rest of the frame unchanged
            crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            vis_crop = overlay(crop_bgr, mask)
            writer.write(_embed_roi(frame, vis_crop, roi))
        else:
            writer.write(overlay(frame, mask))

    cap.release()
    writer.release()
    print(f"Saved overlay video → {output_path}")


def infer_frames(
    model: nn.Module,
    dataset_dir: Path,
    output_dir: Path,
    transform: A.Compose,
    device: torch.device,
    threshold: float,
    roi: Optional[dict],
) -> None:
    """Run inference on every image in JPEGImages/ and save masks + confidence maps.

    Saves compressed NPZ files containing:
      - 'mask': binary segmentation (uint8, 0/1)
      - 'confidence': model confidence (float32, 0.0-1.0)

    If a ROI is active, both arrays cover only the ROI region.
    """
    image_paths = sorted((dataset_dir / "JPEGImages").glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPEGImages found in {dataset_dir}/JPEGImages/")

    output_dir.mkdir(parents=True, exist_ok=True)

    for img_path in tqdm(image_paths, desc="Frame inference"):
        rgb = np.array(Image.open(img_path).convert("RGB"))
        _, mask, confidence = predict(model, rgb, transform, device, threshold, roi)
        # Save both mask and confidence in compressed format
        np.savez_compressed(
            output_dir / f"{img_path.stem}.npz",
            mask=mask,
            confidence=confidence,
        )

    print(f"Saved {len(image_paths)} masks + confidence maps → {output_dir}/")
    print("Load with: data = np.load('file.npz'); mask = data['mask']; conf = data['confidence']")


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/best.pth")
    p.add_argument("--video", default=None)
    p.add_argument("--output-video", default="predictions/overlay.mp4")
    p.add_argument("--frames", action="store_true",
                   help="Run on all frames in labeled-data/JPEGImages/")
    p.add_argument("--dataset", default="labeled-data")
    p.add_argument("--output-dir", default="predictions/masks")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--img-h", type=int, default=None,
                   help="Override inference height (default: from checkpoint cfg)")
    p.add_argument("--img-w", type=int, default=None,
                   help="Override inference width (default: from checkpoint cfg)")
    p.add_argument("--no-roi", action="store_true",
                   help="Ignore roi.json and run on the full frame")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, cfg = load_model(Path(args.checkpoint), device)

    roi = None if args.no_roi else load_roi(ROI_DEFAULT_PATH)
    if roi is not None:
        print(f"ROI active: x={roi['x']} y={roi['y']} {roi['w']}x{roi['h']} px")

    img_h = args.img_h or cfg.get("img_h", 384)
    img_w = args.img_w or cfg.get("img_w", 512)
    transform = get_transform(img_h, img_w)

    if args.video:
        infer_video(model, Path(args.video), Path(args.output_video),
                    transform, device, args.threshold, roi)

    if args.frames:
        infer_frames(model, Path(args.dataset), Path(args.output_dir),
                     transform, device, args.threshold, roi)

    if not args.video and not args.frames:
        print("Nothing to do. Use --video and/or --frames. Run with -h for help.")


if __name__ == "__main__":
    main()
