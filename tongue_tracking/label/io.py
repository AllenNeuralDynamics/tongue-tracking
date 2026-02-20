from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from .models import (
    CategoryDef,
    COCODataset,
    COCOImage,
    COCOMaskAnnotation,
    COCOPointAnnotation,
    COCORectAnnotation,
    FrameAnnotations,
    VideoSettings,
)


# ---------------------------------------------------------------------------
# COCO JSON
# ---------------------------------------------------------------------------

def save_coco(dataset: COCODataset, path: Path) -> None:
    """Atomically write a COCODataset to *path*."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    data = {
        "images": [img.model_dump() for img in dataset.images],
        "annotations": [ann.model_dump() for ann in dataset.annotations],
        "categories": [cat.model_dump() for cat in dataset.categories],
    }
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_coco(path: Path) -> COCODataset:
    """Load a COCODataset from *path*."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    images = [COCOImage(**img) for img in raw.get("images", [])]
    categories = [CategoryDef(**cat) for cat in raw.get("categories", [])]
    annotations: list[COCOMaskAnnotation | COCORectAnnotation | COCOPointAnnotation] = []
    for ann in raw.get("annotations", []):
        if "keypoints" in ann:
            annotations.append(COCOPointAnnotation(**ann))
        elif ann.get("segmentation"):
            annotations.append(COCOMaskAnnotation(**ann))
        else:
            annotations.append(COCORectAnnotation(**ann))
    return COCODataset(images=images, annotations=annotations, categories=categories)


# ---------------------------------------------------------------------------
# Frame ↔ COCO conversion helpers
# ---------------------------------------------------------------------------

def frame_anns_to_coco_dicts(
    frame_anns: dict[int, FrameAnnotations],
    video_path: str,
    categories: list[CategoryDef],
    img_w: int,
    img_h: int,
) -> COCODataset:
    """Convert per-frame annotation dict to a flat COCODataset."""
    images: list[COCOImage] = []
    annotations: list[COCOMaskAnnotation | COCORectAnnotation | COCOPointAnnotation] = []

    for frame_idx, fa in sorted(frame_anns.items()):
        image_id = frame_idx  # use frame index as image id
        images.append(COCOImage(
            id=image_id,
            file_name=f"frames/frame_{frame_idx:06d}.jpg",
            width=img_w,
            height=img_h,
            frame_index=frame_idx,
        ))
        for ann in fa.masks:
            annotations.append(ann.model_copy(update={"image_id": image_id}))
        for ann in fa.rects:
            annotations.append(ann.model_copy(update={"image_id": image_id}))
        for ann in fa.points:
            annotations.append(ann.model_copy(update={"image_id": image_id}))

    return COCODataset(images=images, annotations=annotations, categories=categories)


def coco_dicts_to_frame_anns(dataset: COCODataset) -> dict[int, FrameAnnotations]:
    """Convert a COCODataset back to per-frame annotation dict."""
    # Build image_id → frame_index map
    id_to_frame = {img.id: img.frame_index for img in dataset.images}

    frame_anns: dict[int, FrameAnnotations] = {}
    for img in dataset.images:
        frame_anns[img.frame_index] = FrameAnnotations(frame_index=img.frame_index)

    for ann in dataset.annotations:
        frame_idx = id_to_frame.get(ann.image_id, ann.image_id)
        fa = frame_anns.setdefault(frame_idx, FrameAnnotations(frame_index=frame_idx))
        if isinstance(ann, COCOPointAnnotation):
            fa.points.append(ann)
        elif isinstance(ann, COCOMaskAnnotation):
            fa.masks.append(ann)
        else:
            fa.rects.append(ann)

    return frame_anns


# ---------------------------------------------------------------------------
# Settings JSON
# ---------------------------------------------------------------------------

def save_settings(settings: VideoSettings, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_settings(path: Path) -> VideoSettings:
    return VideoSettings.model_validate_json(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def base64_jpeg(jpeg_bytes: bytes) -> str:
    """Return a data URI for *jpeg_bytes*."""
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()
