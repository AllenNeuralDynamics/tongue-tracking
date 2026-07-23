"""Dataset and augmentation pipeline for tongue segmentation."""

import json
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from .roi import crop_to_roi
from .video_seek import build_frame_index, seek_to_frame

# Tongue class color as defined in labelmap.txt
TONGUE_RGB = np.array([250, 50, 83], dtype=np.uint8)

# Grayscale normalisation stats (average of ImageNet RGB channels)
_MEAN = (0.449,)
_STD = (0.226,)

# Value of a black pixel after normalisation (used for boundary padding)
_NORM_ZERO = -_MEAN[0] / _STD[0]


def build_transforms(
    train: bool, img_h: int = 384, img_w: int = 512, context_frames: int = 0
) -> A.Compose:
    """Build albumentations pipeline.

    For training: resize + heavy geometric & colour augmentation.
    For validation: resize + normalise only.

    When *context_frames* > 0, additional targets are registered so that
    all context frames receive the same spatial and intensity transforms.
    """
    additional_targets: dict[str, str] = {}
    for i in range(1, context_frames + 1):
        additional_targets[f"ctx_m{i}"] = "image"
        additional_targets[f"ctx_p{i}"] = "image"

    resize = A.Resize(img_h, img_w)
    normalise = A.Normalize(mean=_MEAN, std=_STD)
    to_tensor = ToTensorV2()

    if not train:
        return A.Compose(
            [resize, normalise, to_tensor],
            additional_targets=additional_targets,
        )

    return A.Compose(
        [
            resize,
            # ── Geometric ──────────────────────────────────────────────────────
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent={"x": (-0.08, 0.08), "y": (-0.08, 0.08)},
                scale=(0.85, 1.15),
                rotate=(-15, 15),
                border_mode=0,  # cv2.BORDER_CONSTANT
                p=0.7,
            ),
            A.ElasticTransform(alpha=40, sigma=5, p=0.3),
            A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.2),
            # ── Intensity ──────────────────────────────────────────────────────
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.GaussNoise(std_range=(0.01, 0.06), p=0.4),
            # ── Occlusion ──────────────────────────────────────────────────────
            A.CoarseDropout(
                num_holes_range=(1, 4),
                # Scale hole size to crop: ~1/8 to ~1/4 of the shorter side
                hole_height_range=(
                    max(4, min(img_h, img_w) // 8),
                    max(8, min(img_h, img_w) // 4),
                ),
                hole_width_range=(
                    max(4, min(img_h, img_w) // 8),
                    max(8, min(img_h, img_w) // 4),
                ),
                fill=0,
                p=0.2,
            ),
            normalise,
            to_tensor,
        ],
        additional_targets=additional_targets,
    )


def _find_pairs(dataset_dir: Path) -> list[tuple[Path, Path]]:
    """Return sorted list of (image_path, mask_path) for all labeled frames."""
    image_dir = dataset_dir / "JPEGImages"
    mask_dir = dataset_dir / "SegmentationClass"

    def _readable(path: Path) -> bool:
        try:
            Image.open(path).verify()
            return True
        except Exception:
            print(f"WARNING: skipping unreadable file: {path}")
            return False

    pairs = sorted(
        (image_dir / f"{m.stem}.jpg", m)
        for m in mask_dir.glob("*.png")
        if (image_dir / f"{m.stem}.jpg").exists()
        and _readable(m)
        and _readable(image_dir / f"{m.stem}.jpg")
    )
    return pairs


def _parse_export_json(
    dataset_dir: Path,
) -> tuple[dict[str, dict], set[str], dict[str, tuple[str, int]]]:
    """Parse export.json and return (roi_map, false_positive_ids, frame_video_info).

    *roi_map* maps frame_id → ROI dict.
    *false_positive_ids* is the set of frame IDs tagged as false positives.
    *frame_video_info* maps frame_id → (video_path, frame_index).
    All are empty when export.json is missing or unparseable.
    """
    export_path = dataset_dir / "export.json"
    if not export_path.exists():
        return {}, set(), {}
    try:
        data = json.loads(export_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, set(), {}
    frames = data.get("frames", {})
    rois = data.get("rois", {})
    roi_map: dict[str, dict] = {}
    fp_ids: set[str] = set()
    video_info: dict[str, tuple[str, int]] = {}
    for frame_id, meta in frames.items():
        roi = rois.get(meta.get("video", ""))
        if roi is not None:
            roi_map[frame_id] = roi
        if meta.get("false_positive", False):
            fp_ids.add(frame_id)
        video = meta.get("video", "")
        fi = meta.get("frame_index", -1)
        if video and fi >= 0:
            video_info[frame_id] = (video, fi)
    return roi_map, fp_ids, video_info


def _preextract_context_frames(
    dataset_dir: Path,
    video_info: dict[str, tuple[str, int]],
    context_frames: int,
) -> Path:
    """Pre-extract context frames as grayscale JPEGs for fast training.

    Saves to ``dataset_dir/ContextFrames/{frame_id}_m1.jpg`` etc.
    Skips files that already exist, so repeated runs are cheap.
    """
    ctx_dir = dataset_dir / "ContextFrames"
    ctx_dir.mkdir(exist_ok=True)

    # Find which frames still need extraction
    by_video: dict[str, list[tuple[str, int]]] = {}
    for frame_id, (video_path, center_fi) in video_info.items():
        for i in range(1, context_frames + 1):
            for prefix in ("m", "p"):
                if not (ctx_dir / f"{frame_id}_{prefix}{i}.jpg").exists():
                    by_video.setdefault(video_path, []).append((frame_id, center_fi))
                    break
            else:
                continue
            break

    if not by_video:
        return ctx_dir

    total = sum(len(v) for v in by_video.values())
    print(f"Pre-extracting context frames for {total} samples ...")

    n = context_frames
    for video_path, frame_list in by_video.items():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"  WARNING: cannot open {video_path}, skipping")
            continue

        index = build_frame_index(video_path)
        vid_len = (
            index.n_samples
            if index is not None
            else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        )

        # Sort by frame index for sequential access
        frame_list.sort(key=lambda x: x[1])

        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        for frame_id, center_fi in frame_list:
            first = max(0, center_fi - n)
            last = min(vid_len - 1, center_fi + n)

            seek_to_frame(cap, first, index)

            for fi in range(first, last + 1):
                ret, frame = cap.read()
                if not ret:
                    break
                if fi == center_fi:
                    continue
                offset = fi - center_fi
                key = f"m{-offset}" if offset < 0 else f"p{offset}"
                out_path = ctx_dir / f"{frame_id}_{key}.jpg"
                if not out_path.exists():
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    cv2.imwrite(str(out_path), gray, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Write black frames for boundary positions that don't exist
            for i in range(1, n + 1):
                for prefix in ("m", "p"):
                    out_path = ctx_dir / f"{frame_id}_{prefix}{i}.jpg"
                    if not out_path.exists():
                        cv2.imwrite(
                            str(out_path),
                            np.zeros((vid_h, vid_w), dtype=np.uint8),
                        )

        cap.release()

    print("  Context extraction complete.")
    return ctx_dir


class TongueSegDataset(Dataset):
    """Paired image + binary mask dataset.

    The train/val split is deterministic (fixed seed) so that re-running with
    additional labels always assigns the same frames to the same split.
    New frames are appended to the pool; they do NOT reshuffle existing pairs.

    Images and masks are stored at full-frame resolution on disk.  ROI
    cropping is applied at load time using metadata from ``export.json``,
    so changing the ROI never invalidates saved data.

    When *context_frames* > 0, neighbouring frames are decoded from the
    source video and stacked along the channel dimension.  The model
    receives ``(1 + 2*context_frames)`` input channels; the label applies
    only to the centre frame.

    Args:
        dataset_dir: Root of the VOC-style dataset (contains JPEGImages/, SegmentationClass/).
        train: If True, return the training split; otherwise the validation split.
        val_fraction: Fraction of samples held out for validation.
        img_h, img_w: Spatial size fed to the network (must be divisible by 32).
        seed: Fixed seed for the train/val split.
        context_frames: Number of context frames on each side (0 = single-frame).
    """

    def __init__(
        self,
        dataset_dir: Path,
        train: bool = True,
        val_fraction: float = 0.2,
        img_h: int = 384,
        img_w: int = 512,
        seed: int = 42,
        context_frames: int = 0,
    ) -> None:
        pairs = _find_pairs(dataset_dir)
        if not pairs:
            raise ValueError(
                f"No image/mask pairs found in {dataset_dir}. "
                "Run tt-extract first to extract frames."
            )

        # Deterministic shuffle → stable split even as new labels are added
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(pairs))
        n_val = max(1, round(len(pairs) * val_fraction))

        selected = [pairs[i] for i in (idx[n_val:] if train else idx[:n_val])]
        self.image_paths, self.mask_paths = zip(*selected)

        self._roi_map, self._fp_ids, self._video_info = _parse_export_json(dataset_dir)
        self._context_frames = context_frames
        self._train = train
        self.transforms = build_transforms(train, img_h, img_w, context_frames)

        # Pre-extract context frames to disk so __getitem__ only loads JPEGs
        if context_frames > 0:
            self._ctx_dir = _preextract_context_frames(
                dataset_dir, self._video_info, context_frames
            )
        else:
            self._ctx_dir = None

        # Cache per-sample "has tongue pixels" flag (used by weighted sampler)
        self._has_positive: list[bool] | None = None

    def positive_mask(self) -> list[bool]:
        """Return per-sample flag: True if the mask contains any tongue pixels.

        Result is cached after first call.
        """
        if self._has_positive is None:
            self._has_positive = []
            for mask_path in self.mask_paths:
                mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
                self._has_positive.append(
                    bool(np.any(np.all(mask_rgb == TONGUE_RGB, axis=-1)))
                )
        return self._has_positive

    def false_positive_mask(self) -> list[bool]:
        """Return per-sample flag: True if the frame is tagged as a false positive.

        Falls back to all-False for datasets without false-positive metadata.
        """
        return [p.stem in self._fp_ids for p in self.image_paths]

    def __len__(self) -> int:
        return len(self.image_paths)

    # -- Context frame helpers ------------------------------------------------

    def _load_context(
        self, frame_id: str, roi: dict | None, hw: tuple[int, int]
    ) -> dict[str, np.ndarray]:
        """Load pre-extracted context frames from disk.

        Returns a dict of ``ctx_m1``, ``ctx_m2``, ``ctx_p1``, ``ctx_p2`` etc.
        as ``(H, W, 1)`` uint8 arrays.  Missing frames (video boundary or
        unavailable video) are zero-filled.
        """
        h, w = hw
        n = self._context_frames
        zero = np.zeros((h, w, 1), dtype=np.uint8)
        assert self._ctx_dir is not None

        result: dict[str, np.ndarray] = {}
        for i in range(1, n + 1):
            for prefix in ("m", "p"):
                key = f"ctx_{prefix}{i}"
                path = self._ctx_dir / f"{frame_id}_{prefix}{i}.jpg"
                if path.exists():
                    gray = np.array(Image.open(path))
                    if roi is not None:
                        gray = crop_to_roi(gray, roi)
                    result[key] = gray[:, :, np.newaxis]
                else:
                    result[key] = zero

        return result

    @staticmethod
    def _simulate_boundary(tensor: torch.Tensor, n_ctx: int) -> torch.Tensor:
        """Randomly zero leading or trailing context channels (training only).

        Teaches the model to handle partial context at video boundaries.
        """
        n_zero = random.randint(1, n_ctx)
        if random.random() < 0.5:
            # Missing preceding frames
            tensor[:n_zero] = _NORM_ZERO
        else:
            # Missing following frames
            tensor[-n_zero:] = _NORM_ZERO
        return tensor

    # -- Main data loading ----------------------------------------------------

    def __getitem__(self, idx: int):
        image = np.array(Image.open(self.image_paths[idx]).convert("L"))  # (H, W)
        mask_rgb = np.array(Image.open(self.mask_paths[idx]).convert("RGB"))

        # Binary mask: 1 where the pixel matches the tongue colour
        mask = np.all(mask_rgb == TONGUE_RGB, axis=-1).astype(np.float32)

        # Crop to ROI if one is defined for this frame
        roi = self._roi_map.get(self.image_paths[idx].stem)
        if roi is not None:
            image = crop_to_roi(image, roi)
            mask = crop_to_roi(mask, roi)

        # Albumentations expects HWC — add channel dim for grayscale
        image = image[:, :, np.newaxis]

        if self._context_frames == 0:
            out = self.transforms(image=image, mask=mask)
            return out["image"], out["mask"].unsqueeze(0)

        # -- Temporal context mode --
        frame_id = self.image_paths[idx].stem
        ctx = self._load_context(frame_id, roi, image.shape[:2])

        kwargs: dict = {"image": image, "mask": mask}
        for i in range(1, self._context_frames + 1):
            kwargs[f"ctx_m{i}"] = ctx[f"ctx_m{i}"]
            kwargs[f"ctx_p{i}"] = ctx[f"ctx_p{i}"]

        out = self.transforms(**kwargs)

        # Stack channels: [-N, ..., -1, centre, +1, ..., +N]
        channels: list[torch.Tensor] = []
        for i in range(self._context_frames, 0, -1):
            channels.append(out[f"ctx_m{i}"])
        channels.append(out["image"])
        for i in range(1, self._context_frames + 1):
            channels.append(out[f"ctx_p{i}"])
        image_tensor = torch.cat(channels, dim=0)

        # Boundary simulation: randomly zero out context to train robustness
        if self._train and random.random() < 0.02:
            image_tensor = self._simulate_boundary(image_tensor, self._context_frames)

        # mask shape after ToTensorV2: (H, W) → add channel dim → (1, H, W)
        return image_tensor, out["mask"].unsqueeze(0)
