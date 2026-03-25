"""DatasetStore: single gateway for all labeled-data/ I/O.

All reads and writes to the VOC-format dataset go through this class.
Inherits QObject so it can emit change-notification signals.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import traceback
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, Signal

from ..frame_id import make_frame_id as _make_frame_id
from .models import Annotation, CropROI

TONGUE_COLOR = (250, 50, 83)  # RGB


class DatasetStore(QObject):
    """All reads and writes to labeled-data/ go through here."""

    frame_saved = Signal(int, str)  # (frame_idx, video_path)
    frame_removed = Signal(int, str)  # (frame_idx, video_path)

    def __init__(self, root: Path = Path("labeled-data")) -> None:
        super().__init__()
        self._root = root
        self._jpeg_dir = root / "JPEGImages"
        self._seg_class_dir = root / "SegmentationClass"
        self._seg_obj_dir = root / "SegmentationObject"
        self._imageset_dir = root / "ImageSets" / "Segmentation"
        self._default_file = self._imageset_dir / "default.txt"
        self._export_json = root / "export.json"
        # In-memory index of frame IDs currently on disk
        self._index: set[str] = self._load_index()
        # Deferred metadata for batch saves
        self._pending_export_frames: dict[str, tuple[str, int, CropROI | None]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def make_frame_id(frame_idx: int, video_path: str) -> str:
        """Return a collision-safe frame ID: {idx:06d}_{sha256(video_path)[:8].hex()}."""
        return _make_frame_id(frame_idx, video_path)

    def has_frame(self, frame_idx: int, video_path: str) -> bool:
        """Check whether a frame is in the dataset."""
        return self.make_frame_id(frame_idx, video_path) in self._index

    def frame_count(self) -> int:
        """Return the total number of frames in the dataset."""
        return len(self._index)

    def labeled_frames(self, video_path: str) -> list[int]:
        """Return sorted list of frame indices in the dataset for this video."""
        suffix = "_" + hashlib.sha256(video_path.encode()).digest()[:8].hex()
        return sorted(
            int(fid.split("_")[0]) for fid in self._index if fid.endswith(suffix)
        )

    def save_frame(
        self,
        frame_idx: int,
        video_path: str,
        frame_bgr: np.ndarray,
        mask: np.ndarray | None,
        roi: CropROI | None = None,
        *,
        defer_metadata: bool = False,
    ) -> bool:
        """Write one frame + mask to the dataset. Idempotent. Returns True on success.

        Images and masks are saved at full-frame resolution.  ROI cropping
        is deferred to training and inference time so that changing the ROI
        never invalidates data already on disk.

        When *defer_metadata* is True, the in-memory index is updated but
        default.txt and export.json are NOT flushed — call
        :meth:`flush_metadata` once after the batch.
        """
        try:
            for d in [
                self._jpeg_dir,
                self._seg_class_dir,
                self._seg_obj_dir,
                self._imageset_dir,
            ]:
                d.mkdir(parents=True, exist_ok=True)

            frame_id = self.make_frame_id(frame_idx, video_path)

            jpeg_path = self._jpeg_dir / f"{frame_id}.jpg"
            cv2.imwrite(str(jpeg_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Build mask image
            if mask is not None:
                mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
                mask_binary = (mask > 0).astype(np.uint8)
                mask_rgb[mask_binary == 1] = TONGUE_COLOR
            else:
                mask_rgb = np.zeros(
                    (frame_bgr.shape[0], frame_bgr.shape[1], 3), dtype=np.uint8
                )

            # Save masks
            seg_class_path = self._seg_class_dir / f"{frame_id}.png"
            Image.fromarray(mask_rgb).save(seg_class_path)
            seg_obj_path = self._seg_obj_dir / f"{frame_id}.png"
            shutil.copy(seg_class_path, seg_obj_path)

            # Update in-memory index (always)
            self._index.add(frame_id)
            self._pending_export_frames[frame_id] = (video_path, frame_idx, roi)

            if not defer_metadata:
                self._flush_index()
                self._update_export_json_frame(frame_id, video_path, frame_idx, roi)
                self._pending_export_frames.pop(frame_id, None)

            self.frame_saved.emit(frame_idx, video_path)
            return True

        except Exception as e:
            print(f"Failed to export frame {frame_idx}: {e}")
            traceback.print_exc()
            return False

    def flush_metadata(self) -> None:
        """Flush deferred index and export.json writes after a batch save."""
        if not self._pending_export_frames:
            return
        self._flush_index()
        # Batch-update export.json: read once, update all, write once
        export_data: dict = {"frames": {}, "rois": {}, "annotations": {}}
        if self._export_json.exists():
            try:
                export_data = json.loads(self._export_json.read_text(encoding="utf-8"))
                export_data.setdefault("frames", {})
                export_data.setdefault("rois", {})
                export_data.setdefault("annotations", {})
            except Exception:
                pass
        for frame_id, (
            video_path,
            frame_idx,
            roi,
        ) in self._pending_export_frames.items():
            rel_video = os.path.relpath(video_path)
            export_data["frames"][frame_id] = {
                "video": rel_video,
                "frame_index": frame_idx,
            }
            if roi is not None:
                export_data["rois"][rel_video] = roi.model_dump()
        self._atomic_write_json(self._export_json, export_data)
        self._pending_export_frames.clear()

    def remove_frame(self, frame_idx: int, video_path: str) -> None:
        """Remove a frame from the dataset and clean up all associated files."""
        frame_id = self.make_frame_id(frame_idx, video_path)

        # Remove image and mask files
        for subdir in (self._jpeg_dir, self._seg_class_dir, self._seg_obj_dir):
            for ext in (".jpg", ".png"):
                (subdir / f"{frame_id}{ext}").unlink(missing_ok=True)

        # Update in-memory index + default.txt
        self._index.discard(frame_id)
        self._flush_index()

        # Remove from export.json
        if self._export_json.exists():
            try:
                export_data = json.loads(self._export_json.read_text(encoding="utf-8"))
                if frame_id in export_data.get("frames", {}):
                    del export_data["frames"][frame_id]
                    self._atomic_write_json(self._export_json, export_data)
            except Exception:
                pass

        self.frame_removed.emit(frame_idx, video_path)

    def clear_mask(self, frame_idx: int, video_path: str) -> None:
        """Overwrite the mask PNGs with all-black (no tongue). Keeps JPEG and index."""
        frame_id = self.make_frame_id(frame_idx, video_path)
        for subdir in (self._seg_class_dir, self._seg_obj_dir):
            mask_path = subdir / f"{frame_id}.png"
            if mask_path.exists():
                old = np.array(Image.open(mask_path))
                blank = np.zeros_like(old)
                Image.fromarray(blank).save(mask_path)

    def load_mask(
        self,
        frame_idx: int,
        video_path: str,
    ) -> Optional[np.ndarray]:
        """Load mask from disk as a binary float32 array."""
        frame_id = self.make_frame_id(frame_idx, video_path)
        mask_path = self._seg_class_dir / f"{frame_id}.png"

        if not mask_path.exists():
            return None

        try:
            mask_rgb = np.array(Image.open(mask_path))
            return np.any(mask_rgb > 0, axis=-1).astype(np.float32)
        except Exception as e:
            print(f"Failed to load mask from {mask_path}: {e}")
            return None

    def tag_false_positives(self, frame_indices: list[int], video_path: str) -> None:
        """Mark frames as false positives in export.json."""
        if not self._export_json.exists():
            return
        try:
            export_data = json.loads(self._export_json.read_text(encoding="utf-8"))
        except Exception:
            return
        frames = export_data.get("frames", {})
        changed = False
        for fi in frame_indices:
            fid = self.make_frame_id(fi, video_path)
            if fid in frames:
                frames[fid]["false_positive"] = True
                changed = True
        if changed:
            self._atomic_write_json(self._export_json, export_data)

    def merge_from_reviewed(self, review: "PredictionReview") -> int:
        """Copy accepted frames from a reviewed dataset into this canonical dataset.

        For each accepted frame in *review*:
        - Copies JPEGImages, SegmentationClass, SegmentationObject files.
        - Updates canonical export.json (reviewed entry overrides canonical on clash).
        - Rebuilds ImageSets/Segmentation/default.txt.

        Returns the number of frames merged.
        """
        from .review import PredictionReview  # local import avoids circular dep at module level

        accepted = review.accepted_frames()
        if not accepted:
            return 0

        pred_dir = review.predictions_dir
        pred_jpeg = pred_dir / "JPEGImages"
        pred_seg_class = pred_dir / "SegmentationClass"
        pred_seg_obj = pred_dir / "SegmentationObject"
        pred_export_json = pred_dir / "export.json"

        # Load reviewed export.json for original frame metadata
        pred_export_data: dict = {}
        if pred_export_json.exists():
            try:
                pred_export_data = json.loads(
                    pred_export_json.read_text(encoding="utf-8")
                )
            except Exception:
                pass

        # Ensure canonical directories exist
        for d in (
            self._jpeg_dir,
            self._seg_class_dir,
            self._seg_obj_dir,
            self._imageset_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        # Load canonical export.json
        canonical_export: dict = {"frames": {}, "rois": {}, "annotations": {}}
        if self._export_json.exists():
            try:
                canonical_export = json.loads(
                    self._export_json.read_text(encoding="utf-8")
                )
                canonical_export.setdefault("frames", {})
                canonical_export.setdefault("rois", {})
                canonical_export.setdefault("annotations", {})
            except Exception:
                pass

        count = 0
        for frame_info in accepted:
            fid: str = frame_info["frame_id"]

            # Copy image
            src_jpg = pred_jpeg / f"{fid}.jpg"
            dst_jpg = self._jpeg_dir / f"{fid}.jpg"
            if src_jpg.exists():
                shutil.copy2(src_jpg, dst_jpg)

            # Copy segmentation class mask
            src_seg = pred_seg_class / f"{fid}.png"
            dst_seg_class = self._seg_class_dir / f"{fid}.png"
            if src_seg.exists():
                shutil.copy2(src_seg, dst_seg_class)

            # Copy segmentation object mask (fall back to seg class if missing)
            src_obj = pred_seg_obj / f"{fid}.png"
            dst_obj = self._seg_obj_dir / f"{fid}.png"
            if src_obj.exists():
                shutil.copy2(src_obj, dst_obj)
            elif src_seg.exists():
                shutil.copy2(src_seg, dst_obj)

            # Update canonical export.json — reviewed metadata overrides canonical
            pred_frame_meta = pred_export_data.get("frames", {}).get(fid)
            if pred_frame_meta:
                canonical_export["frames"][fid] = {
                    "video": pred_frame_meta.get("video", frame_info.get("video_path", "")),
                    "frame_index": frame_info["fi"],
                }

            self._index.add(fid)
            count += 1

        if count:
            self._flush_index()
            self._atomic_write_json(self._export_json, canonical_export)

        return count

    def update_metadata(
        self,
        rois: dict[str, CropROI],
        annotations: dict[str, list[Annotation]],
    ) -> None:
        """Merge ROI and annotation data into export.json."""
        export_data: dict = {"frames": {}, "rois": {}, "annotations": {}}
        if self._export_json.exists():
            try:
                export_data = json.loads(self._export_json.read_text(encoding="utf-8"))
                export_data.setdefault("frames", {})
                export_data.setdefault("rois", {})
                export_data.setdefault("annotations", {})
            except Exception:
                pass

        # Replace rois/annotations wholesale so stale keys are removed.
        export_data["rois"] = {
            os.path.relpath(vp): roi.model_dump() for vp, roi in rois.items()
        }
        export_data["annotations"] = {
            os.path.relpath(vp): [a.model_dump() for a in anns]
            for vp, anns in annotations.items()
            if anns
        }

        self._atomic_write_json(self._export_json, export_data)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_index(self) -> set[str]:
        """Load frame IDs from default.txt into memory."""
        if self._default_file.exists():
            return {
                line.strip()
                for line in self._default_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        return set()

    def _flush_index(self) -> None:
        """Atomic rewrite of default.txt from the in-memory index."""
        self._imageset_dir.mkdir(parents=True, exist_ok=True)
        content = "".join(f"{fid}\n" for fid in sorted(self._index))
        tmp = self._default_file.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, self._default_file)

    def _update_export_json_frame(
        self,
        frame_id: str,
        video_path: str,
        frame_idx: int,
        roi: CropROI | None,
    ) -> None:
        """Add/update a single frame entry in export.json."""
        export_data: dict = {"frames": {}, "rois": {}, "annotations": {}}
        if self._export_json.exists():
            try:
                export_data = json.loads(self._export_json.read_text(encoding="utf-8"))
                export_data.setdefault("frames", {})
                export_data.setdefault("rois", {})
                export_data.setdefault("annotations", {})
            except Exception:
                pass

        rel_video = os.path.relpath(video_path)
        export_data["frames"][frame_id] = {
            "video": rel_video,
            "frame_index": frame_idx,
        }
        if roi is not None:
            export_data["rois"][rel_video] = roi.model_dump()

        self._atomic_write_json(self._export_json, export_data)

    @staticmethod
    def _atomic_write_json(path: Path, data: dict) -> None:
        """Write JSON atomically via temp file + rename."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)
