"""Simplified I/O - ROI persistence only."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .models import CropROI


def save_roi_json(crop_rois: dict[str, CropROI], path: Path = Path("roi.json")) -> None:
    """Save crop ROIs to JSON file (per video).

    Args:
        crop_rois: dict mapping video_path -> CropROI
        path: Output JSON file path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to serializable format
    data = {video_path: roi.model_dump() for video_path, roi in crop_rois.items()}

    # Atomic write
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_roi_json(path: Path = Path("roi.json")) -> dict[str, CropROI]:
    """Load crop ROIs from JSON file.

    Returns:
        dict mapping video_path -> CropROI
    """
    path = Path(path)
    if not path.exists():
        return {}

    raw = json.loads(path.read_text(encoding="utf-8"))

    # Handle legacy format from tt-roi (single ROI, no video path)
    if "x" in raw and "y" in raw and "w" in raw and "h" in raw:
        # Legacy format: just {x, y, w, h}
        # We can't map it to a specific video, so return empty
        # (user will need to re-select ROI in new GUI)
        return {}

    # New format: {video_path: {x, y, w, h}}
    # Normalise keys to relative paths, but keep originals as fallbacks
    # so that old absolute-path files still match during resolve-based lookup.
    result: dict[str, CropROI] = {}
    for video_path, roi_dict in raw.items():
        roi = CropROI(**roi_dict)
        result[video_path] = roi
        # Also register the relative form if the stored key is absolute
        rel = os.path.relpath(video_path)
        if rel != video_path:
            result[rel] = roi
    return result
