"""Optional GPU-resident video input for inference.

TorchCodec is imported only when requested. Exact presentation-order indexing is
essential: these recordings can have nonuniform timestamps, and saved masks must
retain the same frame indices as sequential OpenCV decoding.
"""

import ctypes
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class DecodedBatch:
    tensors: torch.Tensor
    crop_size: tuple[int, int]
    frames: np.ndarray | None = None
    crops: np.ndarray | None = None


def _load_npp() -> None:
    """Expose the optional wheel's NPP libraries without editing LD_LIBRARY_PATH."""
    try:
        spec = find_spec("nvidia.npp")
    except ModuleNotFoundError:
        return
    if spec is not None and spec.submodule_search_locations:
        directory = Path(next(iter(spec.submodule_search_locations))) / "lib"
        for name in ("libnppc.so.12", "libnppicc.so.12"):
            path = directory / name
            if path.exists():
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


def prepare_rgb(
    rgb: torch.Tensor, roi: dict | None, image_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop NCHW uint8 RGB, then approximate OpenCV gray/resize on device.

    Quantizing grayscale and resized pixels preserves the uint8 preprocessing
    used during training. Decoder color conversion and bilinear rounding can
    still differ by a pixel value from OpenCV; compare trained predictions when
    enabling a new decoder on a dataset.
    """
    if roi is not None:
        x, y, w, h = (roi[k] for k in ("x", "y", "w", "h"))
        rgb = rgb[:, :, y : y + h, x : x + w]
    if rgb.shape[-2] == 0 or rgb.shape[-1] == 0:
        raise ValueError("ROI produces an empty video crop")
    # OpenCV uses fixed-point BT.601 coefficients for RGB -> grayscale.
    pixels = rgb.to(torch.int32)
    gray = (
        (pixels[:, 0] * 9798 + pixels[:, 1] * 19235 + pixels[:, 2] * 3735 + 16384) >> 15
    ).to(torch.uint8)
    resized = (
        F.interpolate(
            gray[:, None].float(), size=image_size, mode="bilinear", align_corners=False
        )
        .round()
        .clamp_(0, 255)
    )
    # Albumentations Normalize uses these constants for the one grayscale channel.
    tensors = (resized - 0.449 * 255.0) * (1.0 / (0.226 * 255.0))
    return gray, tensors


def stack_context(
    tensors: torch.Tensor,
    centers: torch.Tensor,
    context_frames: int,
    first_index: int,
    start_frame: int,
    num_frames: int,
) -> torch.Tensor:
    """Stack neighbors in temporal order; pad outside the read range with black."""
    offsets = torch.arange(-context_frames, context_frames + 1, device=tensors.device)
    indices = centers[:, None] + offsets
    valid = (indices >= start_frame) & (indices < num_frames)
    local = (indices - first_index).clamp(0, len(tensors) - 1)
    return torch.where(
        valid[:, :, None, None],
        tensors[local, 0],
        -0.449 / 0.226,
    )


class TorchCodecReader:
    """Batched CUDA decoder, probed before any output files are opened.

    A dedicated CUDA stream overlaps input preparation with inference. Batches
    are synchronized before crossing the Python thread boundary so the consumer
    never reads unfinished GPU work. Full frames reach the CPU only when an
    overlay or dataset export needs them.
    """

    def __init__(
        self,
        video_path: Path,
        device: torch.device,
        roi: dict | None,
        image_size: tuple[int, int],
        keep_frames: bool,
        expected_frames: int | None = None,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("TorchCodec GPU decoding requires a CUDA device")
        _load_npp()
        from torchcodec.decoders import VideoDecoder, set_cuda_backend

        with set_cuda_backend("beta"):
            self.decoder = VideoDecoder(
                str(video_path), device=device, seek_mode="exact"
            )
        self.num_frames = len(self.decoder)
        if expected_frames is not None and self.num_frames != expected_frames:
            raise RuntimeError(
                f"TorchCodec reports {self.num_frames} frames; MP4 index reports "
                f"{expected_frames}. Refusing ambiguous mask alignment."
            )
        # Trigger codec initialization and detect silent CPU fallback up front.
        probe = self.decoder.get_frames_at(indices=[0]).data
        if probe.device.type != "cuda" or self.decoder.cpu_fallback:
            raise RuntimeError(
                f"Hardware decoding unavailable: {self.decoder.cpu_fallback}"
            )
        # Some streams with unspecified color metadata are converted differently
        # by TorchCodec 0.10's CUDA backend. Refuse them instead of silently
        # changing the intensity distribution seen by the trained model.
        cap = cv2.VideoCapture(str(video_path))
        try:
            ok, reference = cap.read()
        finally:
            cap.release()
        if not ok:
            raise RuntimeError("Could not read an OpenCV reference frame")
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        if roi is not None:
            x, y, w, h = (roi[k] for k in ("x", "y", "w", "h"))
            reference = reference[y : y + h, x : x + w]
        gray, _ = prepare_rgb(probe, roi, image_size)
        actual = gray[0].cpu().numpy()
        if (
            actual.shape != reference.shape
            or np.abs(actual.astype(np.float32) - reference.astype(np.float32)).mean()
            > 2
        ):
            raise RuntimeError(
                "CUDA/OpenCV grayscale probe disagrees (possible color-range "
                "or frame-alignment mismatch); use the OpenCV decoder for this video"
            )
        self.roi = roi
        self.image_size = image_size
        self.keep_frames = keep_frames
        self.device = device
        self.stream = torch.cuda.Stream(device=device)

    def batches(
        self,
        batch_size: int,
        start_frame: int = 0,
        max_frames: int | None = None,
        stride: int = 1,
        context_frames: int = 0,
    ):
        if batch_size < 1 or stride < 1:
            raise ValueError("batch_size and stride must be positive")
        if context_frames and stride != 1:
            raise ValueError(
                "Strided decoding cannot be combined with temporal context"
            )
        stop = self.num_frames
        if max_frames is not None:
            stop = min(stop, start_frame + max_frames * stride)
        cached = None
        cached_first = cached_stop = 0
        for start in range(start_frame, stop, batch_size * stride):
            end = min(stop, start + batch_size * stride)
            with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                centers = torch.arange(start, end, stride, device=self.device)
                if context_frames:
                    first = max(start_frame, start - context_frames)
                    last = min(self.num_frames, end + context_frames)
                    if cached is not None and cached_first <= first < cached_stop:
                        offset = first - cached_first
                        rgb, gray, tensors = (part[offset:] for part in cached)
                        if last > cached_stop:
                            fresh = self.decoder.get_frames_in_range(
                                cached_stop, last
                            ).data
                            fresh_gray, fresh_tensors = prepare_rgb(
                                fresh, self.roi, self.image_size
                            )
                            rgb = torch.cat([rgb, fresh])
                            gray = torch.cat([gray, fresh_gray])
                            tensors = torch.cat([tensors, fresh_tensors])
                    else:
                        rgb = self.decoder.get_frames_in_range(first, last).data
                        gray, tensors = prepare_rgb(rgb, self.roi, self.image_size)
                    # Keep only the overlap. Cloning releases the large decoded
                    # batch and avoids backward keyframe seeks on the next read.
                    count = min(2 * context_frames, len(rgb))
                    cached = tuple(
                        part[-count:].clone() for part in (rgb, gray, tensors)
                    )
                    cached_first, cached_stop = last - count, last
                else:
                    first = start
                    rgb = self.decoder.get_frames_in_range(start, end, step=stride).data
                    gray, tensors = prepare_rgb(rgb, self.roi, self.image_size)
                if context_frames:
                    tensors = stack_context(
                        tensors,
                        centers,
                        context_frames,
                        first,
                        start_frame,
                        self.num_frames,
                    )
                    selected = centers - first
                else:
                    selected = slice(None)
                frames = crops = None
                if self.keep_frames:
                    frames = rgb[selected].flip(1).permute(0, 2, 3, 1).cpu().numpy()
                    crops = gray[selected].cpu().numpy()
                batch = DecodedBatch(tensors, tuple(gray.shape[-2:]), frames, crops)
            self.stream.synchronize()
            yield batch
