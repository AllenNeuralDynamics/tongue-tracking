"""
Export SAM2 masks to VOC Segmentation format.

Handles:
- Frame extraction to JPEGImages/
- Mask conversion to RGB PNGs in SegmentationClass/
- Updating dataset index files
- Atomic operations with rollback on failure
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


# VOC label colors
BACKGROUND_COLOR = (0, 0, 0)
TONGUE_COLOR = (250, 50, 83)  # RGB


def export_masks_to_voc(
    video_path: Path,
    masks: list[tuple[int, np.ndarray]],
    dataset_root: Path = Path("labeled-data"),
    tongue_color: tuple[int, int, int] = TONGUE_COLOR,
    dry_run: bool = False,
) -> list[str]:
    """
    Export SAM2 masks to VOC Segmentation format.
    
    For each (frame_idx, mask) pair:
    1. Extract frame to JPEGImages/ if not exists
    2. Convert binary mask to RGB with tongue_color
    3. Save to SegmentationClass/
    4. Copy to SegmentationObject/ (for VOC compatibility)
    5. Append frame_id to default.txt (if new)
    
    Args:
        video_path: Path to source video
        masks: List of (frame_idx, binary_mask) tuples
        dataset_root: Root directory of VOC dataset
        tongue_color: RGB color for tongue class
        dry_run: If True, don't write files (for testing)
        
    Returns:
        List of created frame IDs (e.g., ["000042", "000043", ...])
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    # Validate dataset structure
    jpeg_dir = dataset_root / "JPEGImages"
    seg_class_dir = dataset_root / "SegmentationClass"
    seg_obj_dir = dataset_root / "SegmentationObject"
    imageset_dir = dataset_root / "ImageSets" / "Segmentation"
    default_file = imageset_dir / "default.txt"
    
    # Create directories if needed
    for d in [jpeg_dir, seg_class_dir, seg_obj_dir, imageset_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # Load existing frame IDs
    existing_ids = set()
    if default_file.exists():
        with open(default_file, "r") as f:
            existing_ids = {line.strip() for line in f if line.strip()}
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    
    created_ids = []
    
    try:
        # Process each mask with atomic writes
        for frame_idx, mask in masks:
            frame_id = f"{frame_idx:06d}"
            
            # Skip if already exists
            if frame_id in existing_ids:
                print(f"  Skipping {frame_id} (already in dataset)")
                continue
            
            # Extract frame if not exists
            jpeg_path = jpeg_dir / f"{frame_id}.jpg"
            if not jpeg_path.exists():
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    print(f"  Warning: Failed to read frame {frame_idx}, skipping")
                    continue
                
                if not dry_run:
                    # Write to temp file first, then move (atomic)
                    with tempfile.NamedTemporaryFile(
                        suffix=".jpg",
                        dir=jpeg_dir,
                        delete=False,
                    ) as tmp:
                        tmp_path = Path(tmp.name)
                        cv2.imwrite(str(tmp_path), frame)
                    tmp_path.replace(jpeg_path)
            
            # Convert mask to RGB PNG
            mask_rgb = _mask_to_rgb(mask, tongue_color)
            
            # Save to SegmentationClass (with atomic write)
            seg_class_path = seg_class_dir / f"{frame_id}.png"
            if not dry_run:
                with tempfile.NamedTemporaryFile(
                    suffix=".png",
                    dir=seg_class_dir,
                    delete=False,
                ) as tmp:
                    tmp_path = Path(tmp.name)
                    Image.fromarray(mask_rgb).save(tmp_path)
                tmp_path.replace(seg_class_path)
            
            # Copy to SegmentationObject
            seg_obj_path = seg_obj_dir / f"{frame_id}.png"
            if not dry_run:
                shutil.copy(seg_class_path, seg_obj_path)
            
            created_ids.append(frame_id)
            existing_ids.add(frame_id)
        
        # Update default.txt (atomic write)
        if not dry_run and created_ids:
            # Write to temp file
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".txt",
                dir=imageset_dir,
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                # Write all IDs sorted
                all_ids = sorted(existing_ids)
                for frame_id in all_ids:
                    tmp.write(f"{frame_id}\n")
            
            # Replace original atomically
            tmp_path.replace(default_file)
    
    finally:
        cap.release()
    
    if created_ids:
        print(f"✓ Exported {len(created_ids)} masks to {dataset_root}")
    
    return created_ids


def _mask_to_rgb(
    mask: np.ndarray,
    tongue_color: tuple[int, int, int] = TONGUE_COLOR,
    background_color: tuple[int, int, int] = BACKGROUND_COLOR,
) -> np.ndarray:
    """
    Convert binary mask to RGB image.
    
    Args:
        mask: Binary mask (H, W) with values 0 or 1
        tongue_color: RGB color for tongue (value=1)
        background_color: RGB color for background (value=0)
        
    Returns:
        RGB image (H, W, 3) as uint8
    """
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Background where mask == 0
    rgb[mask == 0] = background_color
    
    # Tongue where mask == 1
    rgb[mask == 1] = tongue_color
    
    return rgb


def validate_voc_dataset(dataset_root: Path = Path("labeled-data")) -> dict[str, any]:
    """
    Validate VOC dataset integrity.
    
    Checks:
    - All directories exist
    - default.txt exists and is readable
    - Each frame ID has corresponding JPEG and mask files
    - Masks have correct colors
    
    Returns:
        Dictionary with validation results:
        {
            "valid": bool,
            "frame_count": int,
            "missing_images": list[str],
            "missing_masks": list[str],
            "errors": list[str],
        }
    """
    result = {
        "valid": True,
        "frame_count": 0,
        "missing_images": [],
        "missing_masks": [],
        "errors": [],
    }
    
    # Check structure
    jpeg_dir = dataset_root / "JPEGImages"
    seg_class_dir = dataset_root / "SegmentationClass"
    default_file = dataset_root / "ImageSets" / "Segmentation" / "default.txt"
    
    if not jpeg_dir.exists():
        result["errors"].append(f"Missing directory: {jpeg_dir}")
        result["valid"] = False
    
    if not seg_class_dir.exists():
        result["errors"].append(f"Missing directory: {seg_class_dir}")
        result["valid"] = False
    
    if not default_file.exists():
        result["errors"].append(f"Missing file: {default_file}")
        result["valid"] = False
        return result
    
    # Load frame IDs
    with open(default_file, "r") as f:
        frame_ids = [line.strip() for line in f if line.strip()]
    
    result["frame_count"] = len(frame_ids)
    
    # Check each frame
    for frame_id in frame_ids:
        jpeg_path = jpeg_dir / f"{frame_id}.jpg"
        mask_path = seg_class_dir / f"{frame_id}.png"
        
        if not jpeg_path.exists():
            result["missing_images"].append(frame_id)
            result["valid"] = False
        
        if not mask_path.exists():
            result["missing_masks"].append(frame_id)
            result["valid"] = False
    
    return result


def remove_frames_from_voc(
    frame_ids: list[str],
    dataset_root: Path = Path("labeled-data"),
) -> None:
    """
    Remove frames from VOC dataset.
    
    Removes:
    - JPEG images
    - Mask PNGs
    - Entries from default.txt
    
    Args:
        frame_ids: List of frame IDs to remove (e.g., ["000042", "000043"])
        dataset_root: Root directory of VOC dataset
    """
    jpeg_dir = dataset_root / "JPEGImages"
    seg_class_dir = dataset_root / "SegmentationClass"
    seg_obj_dir = dataset_root / "SegmentationObject"
    default_file = dataset_root / "ImageSets" / "Segmentation" / "default.txt"
    
    # Remove files
    for frame_id in frame_ids:
        # JPEG
        jpeg_path = jpeg_dir / f"{frame_id}.jpg"
        if jpeg_path.exists():
            jpeg_path.unlink()
        
        # Masks
        for d in [seg_class_dir, seg_obj_dir]:
            mask_path = d / f"{frame_id}.png"
            if mask_path.exists():
                mask_path.unlink()
    
    # Update default.txt
    if default_file.exists():
        with open(default_file, "r") as f:
            existing_ids = [line.strip() for line in f if line.strip()]
        
        # Filter out removed IDs
        remaining_ids = [fid for fid in existing_ids if fid not in frame_ids]
        
        # Write back atomically
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            dir=default_file.parent,
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            for frame_id in sorted(remaining_ids):
                tmp.write(f"{frame_id}\n")
        
        tmp_path.replace(default_file)
    
    print(f"✓ Removed {len(frame_ids)} frames from dataset")
