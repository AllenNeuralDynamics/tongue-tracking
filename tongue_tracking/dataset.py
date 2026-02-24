"""Dataset and augmentation pipeline for tongue segmentation."""

import json
from pathlib import Path
from typing import Optional

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

# Tongue class color as defined in labelmap.txt
TONGUE_RGB = np.array([250, 50, 83], dtype=np.uint8)

# ImageNet stats for normalisation (reasonable starting point for fine-tuning)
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
            # ── Colour / intensity ─────────────────────────────────────────────
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            A.HueSaturationValue(
                hue_shift_limit=8,
                sat_shift_limit=25,
                val_shift_limit=20,
                p=0.5,
            ),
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
    pairs = sorted(
        (image_dir / f"{m.stem}.jpg", m)
        for m in mask_dir.glob("*.png")
        if (image_dir / f"{m.stem}.jpg").exists()
    )
    return pairs


class TongueSegDataset(Dataset):
    """Paired image + binary mask dataset.

    The train/val split is deterministic (fixed seed) so that re-running with
    additional labels always assigns the same frames to the same split.
    New frames are appended to the pool; they do NOT reshuffle existing pairs.

    If roi.json exists (or roi is passed explicitly), every image and mask is
    cropped to that region before any other processing.

    Args:
        dataset_dir: Root of the VOC-style dataset (contains JPEGImages/, SegmentationClass/).
        train: If True, return the training split; otherwise the validation split.
        val_fraction: Fraction of samples held out for validation.
        img_h, img_w: Spatial size fed to the network (must be divisible by 32).
        seed: Fixed seed for the train/val split.
        roi: Optional {'x','y','w','h'} dict. If None, roi.json is checked automatically.
    """

    def __init__(
        self,
        dataset_dir: Path,
        train: bool = True,
        val_fraction: float = 0.2,
        img_h: int = 384,
        img_w: int = 512,
        seed: int = 42,
        roi: Optional[dict] = None,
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

        # ROI: caller can pass it explicitly or we auto-load roi.json
        self.roi: Optional[dict] = roi if roi is not None else load_roi()

        self.transforms = build_transforms(train, img_h, img_w)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        mask_rgb = np.array(Image.open(self.mask_paths[idx]).convert("RGB"))

        # ── ROI crop (first, before any transform) ────────────────────────────
        if self.roi is not None:
            image = crop_to_roi(image, self.roi)
            mask_rgb = crop_to_roi(mask_rgb, self.roi)

        # Binary mask: 1 where the pixel matches the tongue colour
        mask = np.all(mask_rgb == TONGUE_RGB, axis=-1).astype(np.float32)

        out = self.transforms(image=image, mask=mask)
        # mask shape after ToTensorV2: (H, W) → add channel dim → (1, H, W)
        return out["image"], out["mask"].unsqueeze(0)
