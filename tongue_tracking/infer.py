"""
Run inference with a trained U-Net.

All settings can be stored in ``tt-infer.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Usage
-----
  uv run tt-infer video.mp4
  uv run tt-infer video.mp4 --overlay predictions/overlay.mp4
  uv run tt-infer video.mp4 --save_masks masks.bin
  uv run tt-infer video.mp4 --overlay predictions/overlay.mp4 --save_masks masks.bin

Loading saved masks (.bin + .json sidecar, streaming format)
-------------------------------------------------------------
  import json, numpy as np
  meta = json.load(open('masks.json'))
  packed = np.fromfile('masks.bin', dtype=np.uint8)
  n = np.prod(meta['shape'])
  masks = np.unpackbits(packed)[:n].reshape(meta['shape'])  # (frames, h, w)

Loading saved masks (.npz, compressed format)
----------------------------------------------
  import numpy as np
  data = np.load('masks.npz')
  packed = data['packed_masks']
  shape = tuple(data['shape'])
  masks = np.unpackbits(packed)[:np.prod(shape)].reshape(shape)  # (frames, h, w)
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal, Optional

import albumentations as A
import cv2
import numpy as np
import torch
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
from torch import nn
from tqdm import tqdm

from . import qa
from .frame_id import make_frame_id
from .mask_rle import ParquetMaskWriter
from .roi import crop_to_roi
from .unet import build_model
from .video_decode import DecodedBatch, TorchCodecReader
from .video_seek import build_frame_index, seek_to_frame
from .viz import (
    embed_roi as _embed_roi,
)
from .viz import (
    mask_to_rgb as _mask_to_rgb,
)
from .viz import (
    overlay_mask as overlay,
)
from .viz import (
    place_mask_in_frame as _embed_mask_in_frame,
)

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
    needle_rel = _norm(os.path.relpath(video_path))

    for key, roi in rois.items():
        k = _norm(key)
        if k == needle or k == needle_abs or k == needle_rel:
            return roi

    # Last-resort: resolve the stored key and compare
    for key, roi in rois.items():
        try:
            if _norm(str(Path(key).resolve())) == needle_abs:
                return roi
            if _norm(os.path.relpath(key)) == needle_rel:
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
    cfg["_epoch"] = ckpt.get("epoch", -1) + 1  # 1-based for display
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
    prob = torch.sigmoid(logit).squeeze().cpu().float().numpy()
    prob = cv2.resize(prob, (inp_w, inp_h), interpolation=cv2.INTER_LINEAR)

    confidence = prob.astype(np.float32)
    mask = (prob > threshold).astype(np.uint8)
    return crop, mask, confidence


@torch.no_grad()
def predict_batch(
    model: nn.Module,
    tensors: list[torch.Tensor] | torch.Tensor,
    crop_sizes: list[tuple[int, int]],
    device: torch.device,
    threshold: float = 0.5,
    batch_size: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run model on a batch of pre-transformed tensors.

    *tensors*: list of ``(C, H, W)`` tensors (already transformed).
    *crop_sizes*: original ``(h, w)`` of each crop for resizing output.
    Returns a list of ``(mask, confidence)`` tuples.
    """
    n = len(tensors)
    batch = torch.stack(tensors) if isinstance(tensors, list) else tensors
    if n < batch_size:
        batch = torch.cat([batch, batch[-1:].expand(batch_size - n, -1, -1, -1)])
    if batch.device != device:
        if device.type == "cuda" and batch.device.type == "cpu":
            batch = batch.pin_memory()
        batch = batch.to(device, non_blocking=True)
    amp_dt = _amp_dtype(device)
    with torch.autocast(
        device_type=device.type,
        dtype=amp_dt or torch.float32,
        enabled=amp_dt is not None,
    ):
        probs = torch.sigmoid(model(batch)).squeeze(1).cpu().float().numpy()[:n]

    results: list[tuple[np.ndarray, np.ndarray]] = []
    for i, (inp_h, inp_w) in enumerate(crop_sizes):
        prob = cv2.resize(probs[i], (inp_w, inp_h), interpolation=cv2.INTER_LINEAR)
        mask = (prob > threshold).astype(np.uint8)
        confidence = prob.astype(np.float32)
        results.append((mask, confidence))
    return results


_DEFAULT_BATCH_SIZE = 64


def _produce_batches(producer, q: queue.Queue, stop: threading.Event) -> None:
    """Forward reader failures to inference; let a failed consumer stop prefetch."""
    def put(value):
        while not stop.is_set():
            try:
                q.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    try:
        for batch in producer:
            if stop.is_set():
                break
            put(batch)
    except Exception as exc:
        put(exc)
    finally:
        put(None)


def _open_gpu_reader(
    backend: str,
    video_path: Path,
    device: torch.device,
    roi: dict | None,
    transform: A.Compose,
    keep_frames: bool,
    expected_frames: int | None,
) -> TorchCodecReader | None:
    if backend == "opencv":
        print("Decoder:    OpenCV (CPU)")
        return None
    try:
        resize = transform.transforms[0]
        image_size = (resize.height, resize.width)
        if transform.to_dict() != get_transform(*image_size).to_dict():
            raise ValueError("GPU decoding requires the standard inference transform")
        reader = TorchCodecReader(
            video_path, device, roi, image_size, keep_frames, expected_frames
        )
    except Exception as exc:
        if backend == "torchcodec":
            raise RuntimeError(
                "TorchCodec GPU decoder failed. Install the gpu-decode extra and "
                "FFmpeg with NVDEC support, or use --decoder opencv. "
                f"Reason: {exc}"
            ) from exc
        reason = str(exc).splitlines()[0]
        print(f"Decoder:    OpenCV (CPU); CUDA decoder unavailable: {reason}")
        return None
    print("Decoder:    TorchCodec (CUDA/NVDEC, exact frame indexing)")
    return reader


# Overlay rendering (`overlay`, `_embed_roi`), ROI mask placement
# (`_embed_mask_in_frame`), and `_mask_to_rgb` now live in `tongue_tracking.viz`
# and are imported at the top of this module.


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
    transform: A.Compose,
    batch_size: int,
    context_frames: int = 0,
    max_frames: int | None = None,
    start_frame: int = 0,
    stride: int = 1,
    mp4_index=None,
) -> None:
    """Background thread: decode, crop, and transform batches.

    Each batch item is ``(frame_bgr, crop_gray, tensor)``.
    Yields batches until the video is exhausted.

    When *context_frames* > 0, a sliding window of neighbouring frames is
    maintained and stacked along the channel dimension of the tensor.

    When *stride* > 1 (subset mode) only every *stride*-th frame is decoded.
    The reader seeks to each target by its absolute presentation index
    (frame-exact via *mp4_index*, starting at *start_frame*) rather than
    skipping by frame count, which mis-lands on non-uniform timelines.
    """
    n_ctx = context_frames

    if n_ctx == 0:
        # Original fast path — no context
        frames_read = 0
        abs_idx = start_frame  # absolute presentation index of the next read
        while True:
            batch: list[tuple[np.ndarray, np.ndarray, torch.Tensor]] = []
            for _ in range(batch_size):
                if max_frames is not None and frames_read >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                crop = crop_to_roi(gray, roi) if roi is not None else gray
                tensor = transform(image=crop[:, :, np.newaxis])["image"]
                batch.append((frame, crop, tensor))
                frames_read += 1
                abs_idx += stride
                if stride > 1:
                    # Subset mode: seek to the next target by absolute index. A
                    # frame-count skip (POS_FRAMES += stride) mis-lands on these
                    # non-uniform timelines and would desync the saved frame_index.
                    seek_to_frame(cap, abs_idx, mp4_index)
            if not batch:
                break
            yield batch
        return

    # ── Context mode: sliding window ──────────────────────────────────────
    # Each entry is (frame_bgr, crop_gray, channel_tensor) or None.
    # Transforms are applied once per frame on entry, not re-applied each
    # time the window slides.
    window_size = 1 + 2 * n_ctx
    window: deque[tuple[np.ndarray, np.ndarray, torch.Tensor] | None] = deque(
        maxlen=window_size
    )

    # Pre-compute the zero-padding tensor
    zero_t: torch.Tensor | None = None

    def _decode_entry(
        frame_bgr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        crop = crop_to_roi(gray, roi) if roi is not None else gray
        t = transform(image=crop[:, :, np.newaxis])["image"]
        return (frame_bgr, crop, t)

    # Left padding for frames before the start of the video
    for _ in range(n_ctx):
        window.append(None)

    # Pre-buffer: read center frame + right context for first output
    exhausted = False
    for _ in range(n_ctx + 1):
        ret, frame = cap.read()
        if not ret:
            exhausted = True
            window.append(None)
        else:
            window.append(_decode_entry(frame))

    # ``skip_frames`` (subset mode) is not supported alongside context frames —
    # the caller disables it — so only ``max_frames`` needs honouring here.
    batch: list[tuple[np.ndarray, np.ndarray, torch.Tensor]] = []
    emitted = 0
    while True:
        if max_frames is not None and emitted >= max_frames:
            break

        # Center is always at index n_ctx in the window
        entries = list(window)
        center = entries[n_ctx]
        if center is None:
            break

        frame_bgr, center_crop, _ = center

        # Build multi-channel tensor from pre-computed channel tensors
        channels: list[torch.Tensor] = []
        for entry in entries:
            if entry is not None:
                channels.append(entry[2])
            else:
                if zero_t is None:
                    z = np.zeros_like(center_crop)[:, :, np.newaxis]
                    zero_t = transform(image=z)["image"]
                channels.append(zero_t)

        tensor = torch.cat(channels, dim=0)
        batch.append((frame_bgr, center_crop, tensor))
        emitted += 1

        if len(batch) == batch_size:
            yield batch
            batch = []

        # Slide window: read next frame (or pad with None at end)
        if not exhausted:
            ret, frame = cap.read()
            if not ret:
                exhausted = True
                window.append(None)
            else:
                window.append(_decode_entry(frame))
        else:
            window.append(None)

    if batch:
        yield batch


def _overlay_thread(
    roi: Optional[dict],
    oq: queue.Queue,
    fq: queue.Queue,
    profile_times: Optional[dict] = None,
) -> None:
    """Composite overlay frames and pass rendered numpy arrays to the write queue.

    Receives lists of ``(frame_bgr, crop_gray, mask)`` from *oq*.
    Puts lists of ``np.ndarray`` (BGR frames) into *fq*. ``None`` is the sentinel.
    """
    t_overlay = 0.0
    for batch in iter(oq.get, None):
        frames = []
        for frame, crop_gray, mask in batch:
            t0 = time.perf_counter()
            if roi is not None:
                crop_bgr = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2BGR)
                vis_crop = overlay(crop_bgr, mask)
                frames.append(_embed_roi(frame, vis_crop, roi))
            else:
                frames.append(overlay(frame, mask))
            t_overlay += time.perf_counter() - t0
        fq.put(frames)
    fq.put(None)
    if profile_times is not None:
        profile_times["overlay"] = t_overlay


def _ffmpeg_writer(
    proc: subprocess.Popen,
    fq: queue.Queue,
    profile_times: Optional[dict] = None,
) -> None:
    """Write rendered frames to ffmpeg stdin.

    Receives lists of ``np.ndarray`` from *fq*. ``None`` is the sentinel.
    """
    t_write = 0.0
    stdin = proc.stdin
    assert stdin is not None
    for frames in iter(fq.get, None):
        for frame in frames:
            t0 = time.perf_counter()
            stdin.write(frame.tobytes())
            t_write += time.perf_counter() - t0
    if profile_times is not None:
        profile_times["write"] = t_write


def _cv2_writer(
    vw: cv2.VideoWriter,
    fq: queue.Queue,
    profile_times: Optional[dict] = None,
) -> None:
    """Write rendered frames via OpenCV VideoWriter.

    Receives lists of ``np.ndarray`` from *fq*. ``None`` is the sentinel.
    """
    t_write = 0.0
    for frames in iter(fq.get, None):
        for frame in frames:
            t0 = time.perf_counter()
            vw.write(frame)
            t_write += time.perf_counter() - t0
    if profile_times is not None:
        profile_times["write"] = t_write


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
    profile: bool = False,
    export_dataset_dir: Optional[Path] = None,
    stride: int = 0,
    skip_empty: bool = True,
    gt_dataset_dir: Optional[Path] = None,
    context_frames: int = 0,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    subset: bool = False,
    decoder: Literal["auto", "opencv", "torchcodec"] = "opencv",
) -> dict[str, float]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if decoder not in {"auto", "opencv", "torchcodec"}:
        raise ValueError(f"Unknown decoder: {decoder}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Parse the moov once: reused for the start-frame seek and subset-mode reader
    # below, and n_samples is more reliable than CAP_PROP_FRAME_COUNT here.
    mp4_index = build_frame_index(video_path)
    total = (
        mp4_index.n_samples
        if mp4_index is not None
        else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    )

    init_start = time.perf_counter()
    try:
        gpu_reader = _open_gpu_reader(
            decoder, video_path, device, roi, transform,
            output_path is not None or export_dataset_dir is not None,
            mp4_index.n_samples if mp4_index is not None else None,
        )
    except Exception:
        cap.release()
        raise
    decoder_init_seconds = time.perf_counter() - init_start
    if gpu_reader is not None:
        total = gpu_reader.num_frames

    if start_frame < 0 or start_frame >= total:
        cap.release()
        raise ValueError(f"start_frame must be in [0, {total})")
    if end_frame is not None and end_frame <= start_frame:
        cap.release()
        raise ValueError("end_frame must be greater than start_frame")

    if start_frame > 0 and gpu_reader is None:
        # cv2's frame-number seek is inaccurate on these non-uniform timelines
        # (off by 1-2 frames), which would offset every saved frame_index in a
        # trimmed run. Seek by true presentation time instead.
        seek_to_frame(cap, start_frame, mp4_index)
    max_frames: int | None = None
    if end_frame is not None:
        max_frames = min(end_frame, total) - start_frame
        total = max_frames
    else:
        total -= start_frame

    proc = None
    cv2_vw = None
    overlay_th: threading.Thread | None = None
    write_th: threading.Thread | None = None
    oq: queue.Queue | None = None  # inference → overlay thread
    writer_times: dict[str, float] = {}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        oq = queue.Queue(maxsize=2)
        fq: queue.Queue = queue.Queue(maxsize=2)
        pt = writer_times if profile else None
        overlay_th = threading.Thread(
            target=_overlay_thread, args=(roi, oq, fq, pt), daemon=True
        )
        # Try ffmpeg first, fall back to OpenCV VideoWriter
        if shutil.which("ffmpeg"):
            proc = _open_ffmpeg_writer(output_path, vid_w, vid_h, fps)
            write_th = threading.Thread(
                target=_ffmpeg_writer, args=(proc, fq, pt), daemon=True
            )
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            cv2_vw = cv2.VideoWriter(str(output_path), fourcc, fps, (vid_w, vid_h))
            write_th = threading.Thread(
                target=_cv2_writer, args=(cv2_vw, fq, pt), daemon=True
            )
            print("Warning: ffmpeg not found, using OpenCV VideoWriter (slower)")
        overlay_th.start()
        write_th.start()

    # Mask output formats:
    #   .parquet — COCO RLE per frame, streamed (compact, standard, random-access)
    #   .bin     — raw packed bits per frame, streamed + JSON sidecar
    #   .npz     — packed bits buffered in RAM, saved zlib-compressed (≤1 GiB cap)
    masks_file = None
    masks_packed: bytearray | None = None
    parquet_writer: ParquetMaskWriter | None = None
    mask_count = 0
    mask_h = roi["h"] if roi else vid_h
    mask_w = roi["w"] if roi else vid_w
    if masks_output is not None:
        masks_output.parent.mkdir(parents=True, exist_ok=True)
        if masks_output.suffix == ".npz":
            estimated_gib = total * ((mask_h * mask_w + 7) // 8) / (1024 ** 3)
            if estimated_gib > 1.0:
                raise ValueError(
                    f"Estimated mask data is {estimated_gib:.1f} GiB for {total} frames "
                    f"({mask_h}×{mask_w}px packed) — too large to buffer in RAM. "
                    f"Use .parquet (COCO RLE, compact) or .bin (raw, streamed): "
                    f"--save-masks {masks_output.with_suffix('.parquet')}"
                )
            masks_packed = bytearray()
        elif masks_output.suffix == ".parquet":
            parquet_writer = ParquetMaskWriter(masks_output, mask_h, mask_w, roi, fps)
        else:
            masks_file = open(masks_output, "wb")

    # Dataset export setup
    export_frames: dict[str, dict] = {}
    export_qa_stats: list[tuple[str, dict]] = []  # (frame_id, stats)
    export_qa_masks: list[np.ndarray] = []  # masks for boundary_iou
    rel_video = os.path.relpath(str(video_path))
    if export_dataset_dir is not None:
        for subdir in (
            "JPEGImages",
            "SegmentationClass",
            "SegmentationObject",
            "ImageSets/Segmentation",
        ):
            (export_dataset_dir / subdir).mkdir(parents=True, exist_ok=True)
    if stride <= 0:
        stride = 1

    # Subset mode: skip non-strided frames at the read/decode level instead of
    # at export time.  Requires stride > 1 and no context window.
    if subset and context_frames > 0:
        print(
            "Warning: --subset is not supported with context frames; ignoring --subset"
        )
        subset = False
    _subset_active = subset and stride > 1
    reader_stride = stride if _subset_active else 1
    reader_max_frames = max_frames
    if _subset_active and max_frames is not None:
        reader_max_frames = (max_frames + stride - 1) // stride
    if _subset_active:
        total = (total + stride - 1) // stride
    # Per-frame counter step: in subset mode each decoded frame represents
    # <stride> raw video frames.
    frame_step = stride if _subset_active else 1

    # Ground truth masks for IoU comparison
    gt_masks: dict[int, Path] = {}
    if gt_dataset_dir is not None and export_dataset_dir is not None:
        gt_seg_dir = gt_dataset_dir / "SegmentationClass"
        if gt_seg_dir.exists():
            gt_export_json = gt_dataset_dir / "export.json"
            if gt_export_json.exists():
                gt_data = json.loads(gt_export_json.read_text(encoding="utf-8"))
                for fid, finfo in gt_data.get("frames", {}).items():
                    if finfo.get("video") == rel_video:
                        gt_path = gt_seg_dir / f"{fid}.png"
                        if gt_path.exists():
                            gt_masks[finfo["frame_index"]] = gt_path
            if gt_masks:
                print(f"Ground truth: {len(gt_masks)} masks from {gt_dataset_dir}")
    skipped_empty = 0
    skipped_labeled = 0
    gt_iou_scores: list[float] = []
    export_candidate_count = 0  # counts frames that pass filters (for stride)

    # Absolute video-frame index of the frame currently being processed.
    # Seeded at start_frame so mask frame_index, gt_masks lookup, and
    # make_frame_id stay correct when the run is trimmed (start_frame > 0).
    frame_counter = start_frame

    # Prefetch batches so decode overlaps with GPU inference
    rq: queue.Queue = queue.Queue(maxsize=4)
    stop_reader = threading.Event()
    if gpu_reader is None:
        producer = _frame_reader(
            cap, roi, transform, batch_size, context_frames,
            max_frames=reader_max_frames, start_frame=start_frame,
            stride=reader_stride, mp4_index=mp4_index,
        )
    else:
        producer = gpu_reader.batches(
            batch_size, start_frame, reader_max_frames, reader_stride, context_frames
        )
    reader = threading.Thread(
        target=_produce_batches,
        args=(producer, rq, stop_reader),
        daemon=True,
    )
    reader.start()

    t_queue = 0.0
    t_predict = 0.0
    t_post = 0.0
    processed_frames = 0
    pipeline_start = time.perf_counter()

    pbar = tqdm(total=total, desc="Video inference")
    try:
        while True:
            t0 = time.perf_counter()
            batch = rq.get()
            if batch is None:
                break
            if isinstance(batch, Exception):
                raise RuntimeError("Video reader failed during inference") from batch
            t_queue += time.perf_counter() - t0

            t0 = time.perf_counter()
            if isinstance(batch, DecodedBatch):
                tensors = batch.tensors
                n = len(tensors)
                frames_bgr = batch.frames if batch.frames is not None else [None] * n
                crops_gray = batch.crops if batch.crops is not None else [None] * n
                crop_sizes = [batch.crop_size] * n
            else:
                frames_bgr, crops_gray, tensors = zip(*batch)
                tensors = list(tensors)
                n = len(tensors)
                crop_sizes = [(c.shape[0], c.shape[1]) for c in crops_gray]
            if profile and device.type == "cuda":
                torch.cuda.synchronize(device)
            results = predict_batch(
                model, tensors, crop_sizes, device, threshold, batch_size
            )
            if profile and device.type == "cuda":
                torch.cuda.synchronize(device)
            t_predict += time.perf_counter() - t0

            t0 = time.perf_counter()
            write_batch = []
            for frame, crop_gray, (mask, confidence) in zip(
                frames_bgr, crops_gray, results
            ):
                if masks_file is not None:
                    masks_file.write(np.packbits(mask, axis=None).tobytes())
                    mask_count += 1
                elif masks_packed is not None:
                    masks_packed += np.packbits(mask, axis=None).tobytes()
                    mask_count += 1
                elif parquet_writer is not None:
                    parquet_writer.add(frame_counter, mask, confidence)
                    mask_count += 1
                if oq is not None:
                    write_batch.append((frame, crop_gray, mask))

                # Dataset export: skip labeled, filter by content, then stride
                if export_dataset_dir is not None:
                    # Skip frames that already have labels — no need to re-predict.
                    # But first compute GT IoU so we can evaluate prediction quality.
                    if frame_counter in gt_masks:
                        gt_rgb = np.array(Image.open(gt_masks[frame_counter]))
                        gt_bin = np.any(gt_rgb > 0, axis=-1).astype(np.uint8)
                        # GT masks are full-frame; crop to ROI to match prediction
                        if roi is not None:
                            gt_crop = gt_bin[
                                roi["y"] : roi["y"] + roi["h"],
                                roi["x"] : roi["x"] + roi["w"],
                            ]
                        else:
                            gt_crop = gt_bin
                        if mask.shape == gt_crop.shape:
                            intersection = int((mask & gt_crop).sum())
                            union = int((mask | gt_crop).sum())
                            iou = intersection / max(union, 1)
                            gt_iou_scores.append(iou)
                        skipped_labeled += 1
                        frame_counter += frame_step
                        continue
                    area = int(mask.sum())
                    if skip_empty and area == 0:
                        skipped_empty += 1
                        frame_counter += frame_step
                        continue
                    # Stride downsamples the candidate frames, not raw video frames.
                    # In subset mode frames are already strided at read time, so skip
                    # this filter.
                    if not _subset_active:
                        export_candidate_count += 1
                        if (export_candidate_count - 1) % stride != 0:
                            frame_counter += frame_step
                            continue
                    fid = make_frame_id(frame_counter, rel_video)
                    # Save full-frame JPEG
                    jpeg_path = export_dataset_dir / "JPEGImages" / f"{fid}.jpg"
                    cv2.imwrite(str(jpeg_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    # Embed crop mask into full frame, convert to RGB PNG
                    full_mask = _embed_mask_in_frame(mask, roi, vid_h, vid_w)
                    mask_rgb = _mask_to_rgb(full_mask)
                    seg_class = export_dataset_dir / "SegmentationClass" / f"{fid}.png"
                    Image.fromarray(mask_rgb).save(seg_class)
                    seg_obj = export_dataset_dir / "SegmentationObject" / f"{fid}.png"
                    shutil.copy(seg_class, seg_obj)
                    # Collect frame metadata + QA stats
                    export_frames[fid] = {
                        "video": rel_video,
                        "frame_index": frame_counter,
                    }
                    stats = qa.frame_stats(mask, confidence)
                    export_qa_stats.append((fid, stats))
                    export_qa_masks.append(mask)

                frame_counter += frame_step
            if oq is not None and write_batch:
                oq.put(write_batch)
            t_post += time.perf_counter() - t0

            processed_frames += n
            pbar.update(n)
    finally:
        pbar.close()

        stop_reader.set()
        reader.join()
        cap.release()
        if oq is not None:
            oq.put(None)  # signal overlay thread to stop (chains to write thread)
        if overlay_th is not None:
            overlay_th.join()
        if write_th is not None:
            write_th.join()

        if proc is not None:
            proc.stdin.close()
            proc.wait()
        if cv2_vw is not None:
            cv2_vw.release()
        if masks_file is not None:
            masks_file.close()
        if parquet_writer is not None:
            parquet_writer.close()

    elapsed = time.perf_counter() - pipeline_start
    if profile:
        t_total = t_queue + t_predict + t_post
        print(f"\n── Profile ({'with' if oq else 'without'} overlay) ──")
        print(f"  Decoder startup:   {decoder_init_seconds:7.1f}s (includes exact index scan)")
        print(
            f"  Input queue wait:  {t_queue:7.1f}s  ({t_queue / max(t_total, 1e-9) * 100:4.1f}%)"
        )
        print(
            f"  Predict + copies:  {t_predict:7.1f}s  ({t_predict / max(t_total, 1e-9) * 100:4.1f}%)"
        )
        print(f"  Mask + enqueue:    {t_post:7.1f}s  ({t_post / max(t_total, 1e-9) * 100:4.1f}%)")
        print(f"  Total:             {t_total:7.1f}s")
        print(f"  Pipeline:          {elapsed:7.1f}s  ({processed_frames / max(elapsed, 1e-9):.1f} frames/s)")
        if oq is not None and writer_times:
            print("  Writer thread:")
            print(f"    Overlay:         {writer_times['overlay']:7.1f}s")
            print(f"    ffmpeg write:    {writer_times['write']:7.1f}s")
    if output_path is not None:
        print(f"Saved overlay video → {output_path}")

    # Save masks
    if masks_file is not None:
        import math

        sidecar = masks_output.with_suffix(".json")
        meta = {
            "shape": [mask_count, mask_h, mask_w],
            "bytes_per_frame": math.ceil(mask_h * mask_w / 8),
            "roi": roi,
            "fps": fps,
        }
        sidecar.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        raw_mb = mask_count * mask_h * mask_w / (1024 * 1024)
        packed_mb = masks_output.stat().st_size / (1024 * 1024)
        print(
            f"Saved binary masks → {masks_output} + {sidecar.name}  "
            f"({mask_count} frames, {mask_h}×{mask_w}px)\n"
            f"Packed: {raw_mb:.1f} MB → {packed_mb:.2f} MB ({raw_mb / packed_mb:.1f}x)"
        )
    elif masks_packed is not None:
        packed = np.frombuffer(bytes(masks_packed), dtype=np.uint8)
        np.savez_compressed(
            masks_output,
            packed_masks=packed,
            shape=np.array([mask_count, mask_h, mask_w]),
            roi=roi if roi else {},
            fps=fps,
        )
        raw_mb = mask_count * mask_h * mask_w / (1024 * 1024)
        compressed_mb = masks_output.stat().st_size / (1024 * 1024)
        print(
            f"Saved binary masks → {masks_output}  "
            f"({mask_count} frames, {mask_h}×{mask_w}px)\n"
            f"Compressed: {raw_mb:.1f} MB → {compressed_mb:.2f} MB ({raw_mb / compressed_mb:.1f}x)"
        )
    elif parquet_writer is not None:
        raw_mb = mask_count * mask_h * mask_w / (1024 * 1024)
        rle_mb = masks_output.stat().st_size / (1024 * 1024)
        print(
            f"Saved COCO-RLE masks → {masks_output}  "
            f"({mask_count} frames, {mask_h}×{mask_w}px)\n"
            f"RLE+Parquet: {raw_mb:.1f} MB raw → {rle_mb:.2f} MB "
            f"({raw_mb / max(rle_mb, 1e-9):.1f}x).  Load: "
            f"tongue_tracking.mask_rle.load_rle_table('{masks_output.name}')"
        )

    # Write dataset export (default.txt + export.json with QA)
    if export_dataset_dir is not None and export_qa_stats:
        frame_ids = [fid for fid, _ in export_qa_stats]
        stats_list = [s for _, s in export_qa_stats]
        qa.temporal_stats(stats_list, masks=export_qa_masks or None)
        qa.flag_frames(stats_list)

        # Write default.txt
        default_txt = export_dataset_dir / "ImageSets" / "Segmentation" / "default.txt"
        content = "".join(f"{fid}\n" for fid in sorted(frame_ids))
        tmp = default_txt.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, default_txt)

        # Build and write export.json
        for fid, s in zip(frame_ids, stats_list):
            export_frames[fid]["qa"] = s
        export_data = {
            "frames": export_frames,
            "rois": {rel_video: roi} if roi else {},
            "annotations": {},
            "qa": qa.qa_summary(stats_list, frame_ids),
        }
        export_json = export_dataset_dir / "export.json"
        tmp = export_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(export_data, indent=2), encoding="utf-8")
        os.replace(tmp, export_json)

        flagged = export_data["qa"]["flagged_count"]
        parts = [f"{len(frame_ids)} frames", f"{flagged} flagged"]
        if skipped_labeled:
            parts.append(f"{skipped_labeled} already-labeled skipped")
        if skipped_empty:
            parts.append(f"{skipped_empty} empty skipped")
        if gt_iou_scores:
            arr = np.array(gt_iou_scores)
            parts.append(
                f"GT IoU: mean={arr.mean():.4f} median={np.median(arr):.4f} "
                f"(n={len(arr)})"
            )
        print(f"Saved dataset → {export_dataset_dir}  ({', '.join(parts)})")

    return {
        "frames": processed_frames,
        "decoder_startup_seconds": decoder_init_seconds,
        "pipeline_seconds": elapsed,
        "frames_per_second": processed_frames / max(elapsed, 1e-9),
        "input_wait_seconds": t_queue,
        "prediction_seconds": t_predict,
        "output_seconds": t_post,
    }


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
        None,
        description=(
            "Save per-frame masks. Format from extension: .parquet (COCO RLE, "
            "compact + standard, recommended for long videos), .bin (raw packed "
            "bits + JSON sidecar, streamed), .npz (packed bits, ≤1 GiB in RAM)."
        ),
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
    roi: str | None = Field(
        None, description="Manual ROI as 'x,y,w,h' (overrides export.json lookup)"
    )
    no_roi: bool = Field(
        False, description="Disable ROI cropping and run inference on the full frame"
    )
    batch_size: int = Field(_DEFAULT_BATCH_SIZE, description="Batch size for inference")
    decoder: Literal["auto", "opencv", "torchcodec"] = Field(
        "opencv",
        description=(
            "Video decoder: auto tries TorchCodec CUDA then OpenCV; "
            "opencv forces CPU decoding; torchcodec requires CUDA/NVDEC "
            "(install the gpu-decode extra)."
        ),
    )
    compile_mode: Literal["auto", "on", "off"] = Field(
        "auto",
        description=(
            "Model compilation mode: auto (enable when likely supported), "
            "on (force torch.compile), off (disable compile)."
        ),
    )
    profile: bool = Field(
        False, description="Print per-stage timing breakdown (adds GPU sync overhead)"
    )
    export_dataset: str | None = Field(
        None,
        description="Export predictions as a VOC dataset to this directory (e.g. predictions/)",
    )
    stride: int | None = Field(
        None,
        description="Keep every Nth candidate frame after filtering (default: 1, no downsampling)",
    )
    subset: bool = Field(
        False,
        description=(
            "When combined with --stride, only read and infer every Nth frame "
            "instead of striding at export time. Faster than full inference — "
            "use with --export_dataset to build a quick review subset."
        ),
    )
    include_empty: bool = Field(
        False, description="Include frames with no detected tongue in the export"
    )
    gt_dataset: str | None = Field(
        None,
        description="Ground truth dataset dir for IoU comparison (default: labeled-data/)",
    )
    overlay_start: float | None = Field(
        None,
        description=(
            "Start time in seconds for the overlay video. "
            "Only applies when --overlay is specified."
        ),
    )
    overlay_end: float | None = Field(
        None,
        description=(
            "End time in seconds for the overlay video. "
            "Only applies when --overlay is specified."
        ),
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
        if init_settings.init_kwargs:
            return (init_settings, TomlConfigSettingsSource(settings_cls))
        return (
            CliSettingsSource(
                settings_cls,
                cli_parse_args=True,
                cli_implicit_flags=True,
                cli_kebab_case=True,
            ),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True

        model, cfg = load_model(Path(self.checkpoint), device)

        video_path = Path(self.video)
        if self.roi is not None:
            parts = [int(x) for x in self.roi.split(",")]
            active_roi = {"x": parts[0], "y": parts[1], "w": parts[2], "h": parts[3]}
        elif self.no_roi:
            active_roi = None
        else:
            active_roi = load_roi(video_path, Path(self.export_json))

        img_h = self.img_h or cfg.get("img_h", 384)
        img_w = self.img_w or cfg.get("img_w", 512)
        ctx = cfg.get("context_frames", 0)
        transform = get_transform(img_h, img_w)
        overlay_path = Path(self.overlay) if self.overlay else None
        masks_path = Path(self.save_masks) if self.save_masks else None
        export_dir = Path(self.export_dataset) if self.export_dataset else None

        if overlay_path is None and masks_path is None and export_dir is None:
            print(
                "No output requested. Use --overlay, --save_masks, and/or "
                "--export_dataset. Run with -h for help."
            )
            return

        # ── Config summary ────────────────────────────────────────────────────
        model_name = cfg.get("model", "unet")
        features = tuple(cfg.get("features", [16, 32, 64, 128]))
        in_channels = cfg.get("in_channels", 1)
        epoch = cfg.get("_epoch", "?")

        outputs: list[str] = []
        if overlay_path:
            outputs.append(f"overlay={overlay_path}")
        if masks_path:
            outputs.append(f"masks={masks_path}")
        if export_dir:
            outputs.append(f"export={export_dir}")

        ctx_label = f"  context_frames={ctx}" if ctx else ""

        print(f"\n{'── Config ':─<52}")
        print(f"Device:     {device}")
        print(f"Checkpoint: {self.checkpoint}  (epoch {epoch})")
        print(
            f"Model:      {model_name}  features={features}  in_channels={in_channels}"
        )
        print(f"Image:      {img_w}x{img_h}{ctx_label}")
        print(f"Threshold:  {self.threshold}  batch_size={self.batch_size}")
        print(f"Output:     {', '.join(outputs)}")
        if self.no_roi:
            print("ROI:        disabled (--no-roi)")
        elif active_roi is not None:
            print(
                f"ROI:        [OK]  x={active_roi['x']} y={active_roi['y']} "
                f"{active_roi['w']}x{active_roi['h']} px"
            )
        else:
            print(f"ROI:        [MISSING]  {video_path}")
        print()

        bs = self.batch_size
        compile_requested = self.compile_mode != "off"
        compile_blocked_reason: str | None = None

        if compile_requested and not hasattr(torch, "compile"):
            compile_requested = False
            compile_blocked_reason = (
                "torch.compile is not available in this PyTorch build"
            )

        if (
            compile_requested
            and self.compile_mode == "auto"
            and device.type == "cuda"
            and sys.platform.startswith("win")
        ):
            # CUDA+Windows typically lacks a working Triton backend for Inductor.
            compile_requested = False
            compile_blocked_reason = (
                "compile_mode=auto skipped torch.compile on Windows CUDA "
                "(Triton backend is usually unavailable)"
            )

        if compile_requested:
            print("Compiling model (first batch will be slow)...", flush=True)
            compiled_model = torch.compile(model)
            try:
                # Trigger backend initialization before the main loop so we can
                # gracefully fall back to eager mode if compilation backend fails.
                warmup = torch.zeros(
                    (1, in_channels, img_h, img_w), dtype=torch.float32, device=device
                )
                amp_dt = _amp_dtype(device)
                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=amp_dt or torch.float32,
                        enabled=amp_dt is not None,
                    ),
                ):
                    _ = compiled_model(warmup)
                model = compiled_model
                print("Compile enabled", flush=True)
            except Exception as e:
                model = getattr(compiled_model, "_orig_mod", model)
                msg = str(e)
                if "triton" in msg.lower() or "inductor" in msg.lower():
                    print(
                        "Compile disabled: backend unavailable "
                        "(Triton/Inductor). Continuing in eager mode.",
                        flush=True,
                    )
                else:
                    print(
                        f"Compile disabled due to error: {e}. "
                        "Continuing in eager mode.",
                        flush=True,
                    )
        elif compile_blocked_reason is not None:
            print(f"Compile disabled: {compile_blocked_reason}", flush=True)

        # Ground truth dataset for IoU comparison
        gt_dir: Path | None = None
        if export_dir is not None:
            if self.gt_dataset is not None:
                gt_dir = Path(self.gt_dataset)
            elif Path("labeled-data/export.json").exists():
                gt_dir = Path("labeled-data")

        # Overlay trim: convert optional start/end times (seconds) to frame indices
        overlay_start_frame = 0
        overlay_end_frame: int | None = None
        if overlay_path is not None and (
            self.overlay_start is not None or self.overlay_end is not None
        ):
            _cap = cv2.VideoCapture(str(video_path))
            _fps = _cap.get(cv2.CAP_PROP_FPS) or 30.0
            _total = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            _cap.release()
            if self.overlay_start is not None:
                overlay_start_frame = max(0, round(self.overlay_start * _fps))
            if self.overlay_end is not None:
                overlay_end_frame = min(_total, round(self.overlay_end * _fps))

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
            profile=self.profile,
            export_dataset_dir=export_dir,
            stride=self.stride or 0,
            skip_empty=not self.include_empty,
            gt_dataset_dir=gt_dir,
            context_frames=ctx,
            start_frame=overlay_start_frame,
            end_frame=overlay_end_frame,
            subset=self.subset,
            decoder=self.decoder,
        )


# ── Entry point ────────────────────────────────────────────────────────────────


def main():
    CliApp.run(InferSettings)


if __name__ == "__main__":
    main()
