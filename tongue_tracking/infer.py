"""
Run inference with a trained U-Net.

All settings can be stored in ``tt-infer.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Modes
-----
  uv run tt-infer --video cropped.mp4      # overlay video
  uv run tt-infer --frames                 # masks for labeled frames
  uv run tt-infer --video cropped.mp4 --frames  # both
  uv run tt-infer --video video.mp4 --save-masks masks.npz  # save compressed masks

Loading saved masks
-------------------
  import numpy as np
  data = np.load('masks.npz')
  packed = data['packed_masks']
  shape = tuple(data['shape'])
  masks = np.unpackbits(packed).reshape(shape)  # (frames, h, w) uint8
  
  # Get mask for frame i
  frame_mask = masks[i]  # Binary mask (0 or 1)
  
  # Metadata
  roi = data['roi'].item() if data['roi'].size > 0 else None
  fps = float(data['fps'])
"""

import json
from pathlib import Path
from typing import Optional

import albumentations as A
import cv2
import numpy as np
import torch
from torch import nn
from albumentations.pytorch import ToTensorV2
from PIL import Image
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)
from tqdm import tqdm

from .unet import build_model

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


# ── ROI utilities ──────────────────────────────────────────────────────────────


def load_roi(roi_path: Path = Path("roi.json")) -> dict | None:
    """Load ROI from JSON file. Returns {'x', 'y', 'w', 'h'} or None.
    
    Handles both legacy format (single ROI) and new format (per-video ROI).
    For new format with multiple videos, uses the first ROI found.
    """
    if not roi_path.exists():
        return None
    
    raw = json.loads(roi_path.read_text())
    
    # Legacy format: direct {x, y, w, h}
    if "x" in raw and "y" in raw and "w" in raw and "h" in raw:
        return raw
    
    # New format: {video_path: {x, y, w, h}, ...}
    # Use the first ROI found
    if raw:
        first_video_path = next(iter(raw))
        return raw[first_video_path]
    
    return None


def crop_to_roi(array: np.ndarray, roi: dict) -> np.ndarray:
    """Crop a HxW or HxWxC numpy array to the ROI bounds."""
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    return array[y : y + h, x : x + w]


# ── Model loading ──────────────────────────────────────────────────────────────


def load_model(checkpoint: Path, device: torch.device) -> tuple[nn.Module, dict]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})
    model_name = cfg.get("model", "unet")
    model = build_model(model_name)
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    print(
        f"Loaded {model_name} checkpoint: {checkpoint}  (epoch {ckpt.get('epoch', '?') + 1})"
    )
    return model, cfg


def get_transform(img_h: int, img_w: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(img_h, img_w),
            A.Normalize(mean=_MEAN, std=_STD),
            ToTensorV2(),
        ]
    )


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
        crop_rgb:    The (possibly ROI-cropped) image region fed to the model.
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
        ((1 - alpha) * out[fg].astype(np.float32) + alpha * colour)
        .clip(0, 255)
        .astype(np.uint8)
    )
    return out


def _embed_roi(
    full_frame: np.ndarray, roi_overlay: np.ndarray, roi: dict
) -> np.ndarray:
    """Place the overlaid ROI crop back into the full frame for video output."""
    out = full_frame.copy()
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    out[y : y + h, x : x + w] = cv2.resize(
        roi_overlay, (w, h), interpolation=cv2.INTER_LINEAR
    )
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
    masks_output: Optional[Path] = None,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (vid_w, vid_h))

    # Collect masks if requested
    masks_list = [] if masks_output else None

    for _ in tqdm(range(total), desc="Video inference"):
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        crop_rgb, mask, _ = predict(model, rgb, transform, device, threshold, roi)

        # Store mask for export (ROI-sized)
        if masks_list is not None:
            masks_list.append(mask)

        if roi is not None:
            crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            vis_crop = overlay(crop_bgr, mask)
            writer.write(_embed_roi(frame, vis_crop, roi))
        else:
            writer.write(overlay(frame, mask))

    cap.release()
    writer.release()
    print(f"Saved overlay video → {output_path}")

    # Save compressed binary masks
    if masks_output and masks_list:
        masks_output.parent.mkdir(parents=True, exist_ok=True)
        masks_array = np.array(masks_list, dtype=np.uint8)  # Shape: (frames, h, w)
        
        # Pack bits for 8x compression (8 pixels per byte)
        packed = np.packbits(masks_array, axis=None)
        
        # Save with metadata to reconstruct
        np.savez_compressed(
            masks_output,
            packed_masks=packed,
            shape=masks_array.shape,
            roi=roi if roi else {},
            fps=fps,
        )
        
        original_mb = masks_array.nbytes / (1024 * 1024)
        compressed_mb = masks_output.stat().st_size / (1024 * 1024)
        ratio = original_mb / compressed_mb if compressed_mb > 0 else 0
        print(
            f"Saved binary masks → {masks_output}  "
            f"({masks_array.shape[0]} frames, {masks_array.shape[1]}×{masks_array.shape[2]}px)\n"
            f"Compression: {original_mb:.1f} MB → {compressed_mb:.2f} MB ({ratio:.1f}x)"
        )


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
    """
    image_paths = sorted((dataset_dir / "JPEGImages").glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPEGImages found in {dataset_dir}/JPEGImages/")

    output_dir.mkdir(parents=True, exist_ok=True)

    for img_path in tqdm(image_paths, desc="Frame inference"):
        rgb = np.array(Image.open(img_path).convert("RGB"))
        _, mask, confidence = predict(model, rgb, transform, device, threshold, roi)
        np.savez_compressed(
            output_dir / f"{img_path.stem}.npz",
            mask=mask,
            confidence=confidence,
        )

    print(f"Saved {len(image_paths)} masks + confidence maps → {output_dir}/")
    print(
        "Load with: data = np.load('file.npz'); mask = data['mask']; conf = data['confidence']"
    )


# ── Settings ───────────────────────────────────────────────────────────────────


class InferSettings(BaseSettings):
    """Settings for tt-infer. Can be stored in ``tt-infer.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-infer.toml")

    checkpoint: str = Field(
        "checkpoints/best.pth", description="Checkpoint file to load"
    )
    video: str | None = Field(None, description="Input video path for overlay output")
    output_video: str = Field(
        "predictions/overlay.mp4", description="Overlay video output path"
    )
    frames: bool = Field(
        False, description="Run on all frames in labeled-data/JPEGImages/"
    )
    dataset: str = Field(
        "labeled-data", description="Dataset directory for --frames mode"
    )
    output_dir: str = Field(
        "predictions/masks", description="Output directory for frame masks"
    )
    threshold: float = Field(0.5, description="Sigmoid threshold for binary mask")
    img_h: int | None = Field(
        None, description="Override inference height (default: from checkpoint)"
    )
    img_w: int | None = Field(
        None, description="Override inference width (default: from checkpoint)"
    )
    roi: bool = Field(
        True, description="Use roi.json if it exists (--no-roi to run on full frame)"
    )
    save_masks: str | None = Field(
        None,
        description="Save binary masks to compressed .npz file (e.g., 'masks.npz')",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            CliSettingsSource(settings_cls, cli_parse_args=True),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")

        model, cfg = load_model(Path(self.checkpoint), device)

        active_roi = None if not self.roi else load_roi()
        if active_roi is not None:
            print(
                f"ROI active: x={active_roi['x']} y={active_roi['y']} {active_roi['w']}x{active_roi['h']} px"
            )

        img_h = self.img_h or cfg.get("img_h", 384)
        img_w = self.img_w or cfg.get("img_w", 512)
        transform = get_transform(img_h, img_w)

        if self.video:
            infer_video(
                model,
                Path(self.video),
                Path(self.output_video),
                transform,
                device,
                self.threshold,
                active_roi,
                masks_output=Path(self.save_masks) if self.save_masks else None,
            )

        if self.frames:
            infer_frames(
                model,
                Path(self.dataset),
                Path(self.output_dir),
                transform,
                device,
                self.threshold,
                active_roi,
            )

        if not self.video and not self.frames:
            print("Nothing to do. Use --video and/or --frames. Run with -h for help.")


# ── Entry point ────────────────────────────────────────────────────────────────


def main():
    CliApp.run(InferSettings)


if __name__ == "__main__":
    main()
