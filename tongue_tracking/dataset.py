"""Dataset and augmentation pipeline for tongue segmentation."""

import json
from pathlib import Path

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from .roi import crop_to_roi

# Tongue class color as defined in labelmap.txt
TONGUE_RGB = np.array([250, 50, 83], dtype=np.uint8)

# Grayscale normalisation stats (average of ImageNet RGB channels)
_MEAN = (0.449,)
_STD = (0.226,)


def build_transforms(train: bool, img_h: int = 384, img_w: int = 512) -> A.Compose:
    """Build albumentations pipeline.

    For training: resize + heavy geometric & colour augmentation.
    For validation: resize + normalise only.
    """
    resize = A.Resize(img_h, img_w)
    normalise = A.Normalize(mean=_MEAN, std=_STD)
    to_tensor = ToTensorV2()

    if not train:
        return A.Compose([resize, normalise, to_tensor])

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
        ]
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


def _parse_export_json(dataset_dir: Path) -> tuple[dict[str, dict], set[str]]:
    """Parse export.json and return (roi_map, false_positive_ids).

    *roi_map* maps frame_id → ROI dict.
    *false_positive_ids* is the set of frame IDs tagged as false positives.
    Both are empty when export.json is missing or unparseable.
    """
    export_path = dataset_dir / "export.json"
    if not export_path.exists():
        return {}, set()
    try:
        data = json.loads(export_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, set()
    frames = data.get("frames", {})
    rois = data.get("rois", {})
    roi_map: dict[str, dict] = {}
    fp_ids: set[str] = set()
    for frame_id, meta in frames.items():
        roi = rois.get(meta.get("video", ""))
        if roi is not None:
            roi_map[frame_id] = roi
        if meta.get("false_positive", False):
            fp_ids.add(frame_id)
    return roi_map, fp_ids


class TongueSegDataset(Dataset):
    """Paired image + binary mask dataset.

    The train/val split is deterministic (fixed seed) so that re-running with
    additional labels always assigns the same frames to the same split.
    New frames are appended to the pool; they do NOT reshuffle existing pairs.

    Images and masks are stored at full-frame resolution on disk.  ROI
    cropping is applied at load time using metadata from ``export.json``,
    so changing the ROI never invalidates saved data.

    Args:
        dataset_dir: Root of the VOC-style dataset (contains JPEGImages/, SegmentationClass/).
        train: If True, return the training split; otherwise the validation split.
        val_fraction: Fraction of samples held out for validation.
        img_h, img_w: Spatial size fed to the network (must be divisible by 32).
        seed: Fixed seed for the train/val split.
    """

    def __init__(
        self,
        dataset_dir: Path,
        train: bool = True,
        val_fraction: float = 0.2,
        img_h: int = 384,
        img_w: int = 512,
        seed: int = 42,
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

        self._roi_map, self._fp_ids = _parse_export_json(dataset_dir)
        self.transforms = build_transforms(train, img_h, img_w)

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
                self._has_positive.append(bool(np.any(np.all(mask_rgb == TONGUE_RGB, axis=-1))))
        return self._has_positive

    def false_positive_mask(self) -> list[bool]:
        """Return per-sample flag: True if the frame is tagged as a false positive.

        Falls back to all-False for datasets without false-positive metadata.
        """
        return [p.stem in self._fp_ids for p in self.image_paths]

    def __len__(self) -> int:
        return len(self.image_paths)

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

        out = self.transforms(image=image, mask=mask)
        # mask shape after ToTensorV2: (H, W) → add channel dim → (1, H, W)
        return out["image"], out["mask"].unsqueeze(0)
