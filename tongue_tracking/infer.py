"""
Run inference with a trained U-Net.

All settings can be stored in ``tt-infer.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Usage
-----
  uv run tt-infer video.mp4
  uv run tt-infer video.mp4 --overlay predictions/overlay.mp4
  uv run tt-infer video.mp4 --save_masks masks.npz
  uv run tt-infer video.mp4 --overlay predictions/overlay.mp4 --save_masks masks.npz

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
import queue
import shutil
import subprocess
import threading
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
    CliPositionalArg,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)
from tqdm import tqdm

from .roi import crop_to_roi
from .unet import build_model

_MEAN = (0.449,)
_STD = (0.226,)


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    """Best autocast dtype for *device* (BF16 > FP16 > None)."""
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


_DEFAULT_EXPORT_JSON = Path("labeled-data/export.json")


def load_roi(video_path: Path, export_json: Path = _DEFAULT_EXPORT_JSON) -> dict | None:
    """Load the ROI for a specific video from the ``rois`` section of export.json.

    The JSON file is expected to be the labeling app export at
    ``labeled-data/export.json``, whose ``rois`` key maps video paths to
    ``{x, y, w, h}`` dicts.

    Path separators and case are normalised before matching.
    Returns a dict with keys 'x', 'y', 'w', 'h', or None if not found.
    """
    if not export_json.exists():
        print(f"Warning: {export_json} not found (cwd={Path.cwd()})")
        return None

    data = json.loads(export_json.read_text(encoding="utf-8"))
    rois = data.get("rois", {})
    if not rois:
        print(f"Warning: no 'rois' key found in {export_json}")
        return None

    def _norm(p: str) -> str:
        return p.replace("\\", "/").lower()

    needle = _norm(str(video_path))
    needle_abs = _norm(str(video_path.resolve()))

    for key, roi in rois.items():
        k = _norm(key)
        if k == needle or k == needle_abs:
            return roi

    # Last-resort: resolve the stored key and compare
    for key, roi in rois.items():
        try:
            if _norm(str(Path(key).resolve())) == needle_abs:
                return roi
        except Exception:
            pass

    print(
        f"Warning: no ROI found in {export_json} for video: {video_path}\n"
        f"  Available keys: {list(rois.keys())}"
    )
    return None


# ── Model loading ──────────────────────────────────────────────────────────────


def load_model(checkpoint: Path, device: torch.device) -> tuple[nn.Module, dict]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})
    model_name = cfg.get("model", "unet")
    features = tuple(cfg.get("features", [16, 32, 64, 128]))
    in_channels = cfg.get("in_channels", 1)
    model = build_model(model_name, features=features, in_channels=in_channels)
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
    image_gray: np.ndarray,
    transform: A.Compose,
    device: torch.device,
    threshold: float = 0.5,
    roi: Optional[dict] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run model on one grayscale frame.

    Parameters:
        image_gray: ``(H, W)`` uint8 grayscale image.

    Returns:
        crop:        The (possibly ROI-cropped) grayscale region fed to the model.
        mask:        Binary mask (uint8, 0/1) at the size of *crop*.
        confidence:  Float32 confidence map (0.0-1.0) at the size of *crop*.
    """
    crop = crop_to_roi(image_gray, roi) if roi is not None else image_gray
    inp_h, inp_w = crop.shape[:2]

    inp = crop[:, :, np.newaxis]  # (H, W, 1) for albumentations
    tensor = transform(image=inp)["image"].unsqueeze(0).to(device)
    amp_dt = _amp_dtype(device)
    with torch.autocast(
        device_type=device.type,
        dtype=amp_dt or torch.float32,
        enabled=amp_dt is not None,
    ):
        logit = model(tensor)
    prob = torch.sigmoid(logit).squeeze().cpu().numpy()
    prob = cv2.resize(prob, (inp_w, inp_h), interpolation=cv2.INTER_LINEAR)

    confidence = prob.astype(np.float32)
    mask = (prob > threshold).astype(np.uint8)
    return crop, mask, confidence


@torch.no_grad()
def predict_batch(
    model: nn.Module,
    crops: list[np.ndarray],
    transform: A.Compose,
    device: torch.device,
    threshold: float = 0.5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run model on a batch of already-cropped grayscale frames.

    Each crop is ``(H, W)`` uint8.  Returns a list of ``(mask, confidence)``
    tuples, one per input crop.
    """
    tensors = [transform(image=c[:, :, np.newaxis])["image"] for c in crops]
    batch = torch.stack(tensors).pin_memory().to(device, non_blocking=True)
    amp_dt = _amp_dtype(device)
    with torch.autocast(
        device_type=device.type,
        dtype=amp_dt or torch.float32,
        enabled=amp_dt is not None,
    ):
        probs = torch.sigmoid(model(batch)).squeeze(1).cpu().numpy()

    results: list[tuple[np.ndarray, np.ndarray]] = []
    for i, crop in enumerate(crops):
        inp_h, inp_w = crop.shape[:2]
        prob = cv2.resize(probs[i], (inp_w, inp_h), interpolation=cv2.INTER_LINEAR)
        mask = (prob > threshold).astype(np.uint8)
        confidence = prob.astype(np.float32)
        results.append((mask, confidence))
    return results


def _auto_batch_size(
    model: nn.Module,
    transform: A.Compose,
    sample_hw: tuple[int, int],
    device: torch.device,
    cap: int = 128,
) -> int:
    """Determine the largest batch size that fits in GPU memory.

    Runs a single trial forward pass, measures memory usage, and scales up
    to fill ~80 % of free VRAM.  Returns 1 on CPU.
    """
    if device.type != "cuda":
        return 1

    dummy = np.zeros((sample_hw[0], sample_hw[1], 1), dtype=np.uint8)
    tensor = transform(image=dummy)["image"].unsqueeze(0).to(device)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    mem_before = torch.cuda.memory_allocated(device)
    with torch.no_grad():
        model(tensor)
    torch.cuda.synchronize(device)
    mem_after = torch.cuda.peak_memory_allocated(device)

    per_sample = max(mem_after - mem_before, 1)
    free = torch.cuda.mem_get_info(device)[0]
    batch = int(free * 0.8 / per_sample)
    return max(1, min(batch, cap))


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


# ── Video encoding ─────────────────────────────────────────────────────────────


def _open_ffmpeg_writer(
    output_path: Path, width: int, height: int, fps: float
) -> subprocess.Popen:
    """Open an ffmpeg process that accepts raw BGR24 frames on stdin."""
    use_nvenc = shutil.which("nvidia-smi") is not None
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if use_nvenc:
        cmd += [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p1",
            "-tune",
            "ll",
            "-rc",
            "constqp",
            "-qp",
            "23",
        ]
    else:
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"]
    keyint = max(1, round(fps))
    cmd += [
        "-g",
        str(keyint),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)


# ── Inference modes ────────────────────────────────────────────────────────────


def _frame_reader(
    cap: cv2.VideoCapture,
    roi: Optional[dict],
    batch_size: int,
    q: queue.Queue,
) -> None:
    """Background thread: decode + crop batches and enqueue them.

    Puts ``None`` as a sentinel when the video is exhausted.
    """
    while True:
        batch: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(batch_size):
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            crop = crop_to_roi(gray, roi) if roi is not None else gray
            batch.append((frame, crop))
        q.put(batch if batch else None)
        if not batch:
            break


def infer_video(
    model: nn.Module,
    video_path: Path,
    output_path: Optional[Path],
    transform: A.Compose,
    device: torch.device,
    threshold: float,
    roi: Optional[dict],
    masks_output: Optional[Path] = None,
    batch_size: int = 1,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    proc = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        proc = _open_ffmpeg_writer(output_path, vid_w, vid_h, fps)

    # Collect masks if requested
    masks_list = [] if masks_output else None

    # Prefetch up to 2 batches so decode overlaps with GPU inference
    q: queue.Queue = queue.Queue(maxsize=2)
    reader = threading.Thread(
        target=_frame_reader, args=(cap, roi, batch_size, q), daemon=True
    )
    reader.start()

    pbar = tqdm(total=total, desc="Video inference")
    while True:
        batch = q.get()
        if batch is None:
            break

        frames_bgr, crops_gray = zip(*batch)
        results = predict_batch(model, list(crops_gray), transform, device, threshold)

        for frame, crop_gray, (mask, _confidence) in zip(
            frames_bgr, crops_gray, results
        ):
            if masks_list is not None:
                masks_list.append(mask)

            if proc is not None:
                if roi is not None:
                    crop_bgr = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)
                    vis_crop = overlay(crop_bgr, mask)
                    proc.stdin.write(_embed_roi(frame, vis_crop, roi).tobytes())  # type: ignore[union-attr]
                else:
                    proc.stdin.write(overlay(frame, mask).tobytes())  # type: ignore[union-attr]

        pbar.update(len(batch))
    pbar.close()

    reader.join()
    cap.release()
    if proc is not None:
        proc.stdin.close()  # type: ignore[union-attr]
        proc.wait()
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
        gray = np.array(Image.open(img_path).convert("L"))
        _, mask, confidence = predict(model, gray, transform, device, threshold, roi)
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

    video: CliPositionalArg[str]
    checkpoint: str = Field(
        "checkpoints/unet/best.pth", description="Checkpoint file to load"
    )
    overlay: str | None = Field(
        None,
        description="Save overlay video to this path (e.g. predictions/overlay.mp4)",
    )
    save_masks: str | None = Field(
        None, description="Save binary masks to compressed .npz file (e.g. masks.npz)"
    )
    threshold: float = Field(0.5, description="Sigmoid threshold for binary mask")
    img_h: int | None = Field(
        None, description="Override inference height (default: from checkpoint)"
    )
    img_w: int | None = Field(
        None, description="Override inference width (default: from checkpoint)"
    )
    export_json: str = Field(
        str(_DEFAULT_EXPORT_JSON),
        description="Path to labeled-data/export.json (used to read per-video ROIs)",
    )
    no_roi: bool = Field(
        False, description="Disable ROI cropping and run inference on the full frame"
    )
    batch_size: int = Field(
        0, description="Batch size for inference (0 = auto-detect from GPU memory)"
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
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
        print(f"Device: {device}")

        model, cfg = load_model(Path(self.checkpoint), device)
        model = torch.compile(model)

        video_path = Path(self.video)
        active_roi = (
            None if self.no_roi else load_roi(video_path, Path(self.export_json))
        )
        if self.no_roi:
            print("ROI check: disabled (--no-roi)")
        elif active_roi is not None:
            print(
                f"ROI check: [OK]  {video_path}\n"
                f"           x={active_roi['x']} y={active_roi['y']} "
                f"{active_roi['w']}x{active_roi['h']} px"
            )
        else:
            print(f"ROI check: [MISSING]  {video_path}")

        img_h = self.img_h or cfg.get("img_h", 384)
        img_w = self.img_w or cfg.get("img_w", 512)
        transform = get_transform(img_h, img_w)
        overlay_path = Path(self.overlay) if self.overlay else None
        masks_path = Path(self.save_masks) if self.save_masks else None

        if overlay_path is None and masks_path is None:
            print(
                "No output requested. Use --overlay and/or --save_masks. Run with -h for help."
            )
            return

        if self.batch_size > 0:
            bs = self.batch_size
        else:
            # Determine ROI crop size for the auto-sizing dummy tensor
            if active_roi is not None:
                sample_hw = (active_roi["h"], active_roi["w"])
            else:
                cap = cv2.VideoCapture(str(video_path))
                sample_hw = (
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                )
                cap.release()
            bs = _auto_batch_size(model, transform, sample_hw, device)
        print(f"Batch size: {bs}")

        infer_video(
            model,
            video_path,
            overlay_path,
            transform,
            device,
            self.threshold,
            active_roi,
            masks_output=masks_path,
            batch_size=bs,
        )


# ── Entry point ────────────────────────────────────────────────────────────────


def main():
    CliApp.run(InferSettings)


if __name__ == "__main__":
    main()
