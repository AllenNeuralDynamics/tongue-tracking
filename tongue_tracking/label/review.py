"""PredictionReview: domain logic for curating inference predictions.

Pure Python — no Qt, no signals, no torch.  Reads prediction mask PNGs
and export.json; may backfill missing ROI data into the predictions directory.
"""

from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .models import CurationStatus

_TONGUE_COLOR = (250, 50, 83)  # RGB — same value as in DatasetStore


class PredictionReview:
    """Encapsulates prediction review state and operations."""

    def __init__(self, predictions_dir: Path) -> None:
        self.predictions_dir = predictions_dir
        self.review_filter: str = "pending"  # "all" | "flagged" | "pending"

        export_json = predictions_dir / "export.json"
        export_data = json.loads(export_json.read_text(encoding="utf-8"))

        raw_frames: dict = export_data.get("frames", {})

        # Per-frame QA stats live inside export_data["frames"][fid]["qa"]
        # (written by tt-qa or tt-infer --export-dataset).
        self.frames: dict[int, dict] = {}
        self._fid_to_fi: dict[str, int] = {}
        self._fi_to_fid: dict[int, str] = {}

        for fid, finfo in raw_frames.items():
            fi = finfo["frame_index"]
            qa = finfo.get("qa", {})
            self.frames[fi] = {
                "frame_id": fid,
                "video": finfo.get("video", ""),
                "frame_index": fi,
                "qa": qa,
                "flags": qa.get("flags", []),
            }
            self._fid_to_fi[fid] = fi
            self._fi_to_fid[fi] = fid

        # Curation state — load persisted decisions from export.json, default PENDING
        self.curation: dict[int, CurationStatus] = {}
        for finfo_val in raw_frames.values():
            fi_val = finfo_val["frame_index"]
            decision = finfo_val.get("review_decision")
            if decision:
                try:
                    self.curation[fi_val] = CurationStatus(decision)
                except ValueError:
                    self.curation[fi_val] = CurationStatus.PENDING
            else:
                self.curation[fi_val] = CurationStatus.PENDING

        # Frames where a positive prediction was marked as "no tongue"
        self.false_positives: set[int] = set()

        # Extract ROI from predictions export (first entry)
        rois = export_data.get("rois", {})
        self.roi: dict | None = next(iter(rois.values()), None) if rois else None

        # Store video path from predictions
        first_frame = next(iter(self.frames.values()), None)
        self.video_path: str = first_frame["video"] if first_frame else ""

    def backfill_roi(self, roi: dict) -> None:
        """Write a missing ROI into the predictions export.json."""
        if self.roi is not None:
            return  # already has one
        export_json = self.predictions_dir / "export.json"
        data = json.loads(export_json.read_text(encoding="utf-8"))
        rel_video = self.video_path
        data.setdefault("rois", {})[rel_video] = roi
        tmp = export_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(export_json)
        self.roi = roi

    def persist_curation(self, fi: int, status: CurationStatus) -> None:
        """Persist a curation decision for a frame into the reviewed export.json."""
        fid = self._fi_to_fid.get(fi)
        if fid is None:
            return
        export_json = self.predictions_dir / "export.json"
        try:
            data = json.loads(export_json.read_text(encoding="utf-8"))
            if fid in data.get("frames", {}):
                data["frames"][fid]["review_decision"] = status.value
                tmp = export_json.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
                tmp.replace(export_json)
        except Exception as e:
            print(f"Failed to persist curation for {fid}: {e}")

    def save_reviewed_frame(
        self, fi: int, frame_bgr: np.ndarray, mask: np.ndarray | None
    ) -> None:
        """Save updated image and mask for a frame into the reviewed dataset."""
        fid = self._fi_to_fid.get(fi)
        if fid is None:
            return
        jpeg_dir = self.predictions_dir / "JPEGImages"
        seg_class_dir = self.predictions_dir / "SegmentationClass"
        seg_obj_dir = self.predictions_dir / "SegmentationObject"
        for d in (jpeg_dir, seg_class_dir, seg_obj_dir):
            d.mkdir(parents=True, exist_ok=True)

        jpeg_path = jpeg_dir / f"{fid}.jpg"
        cv2.imwrite(str(jpeg_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if mask is not None:
            mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
            mask_binary = (mask > 0).astype(np.uint8)
            mask_rgb[mask_binary == 1] = _TONGUE_COLOR
        else:
            h, w = frame_bgr.shape[:2]
            mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)

        seg_class_path = seg_class_dir / f"{fid}.png"
        Image.fromarray(mask_rgb).save(seg_class_path)
        seg_obj_path = seg_obj_dir / f"{fid}.png"
        shutil.copy(seg_class_path, seg_obj_path)

        # Invalidate the per-frame mask cache so load_mask returns the new data
        self._load_mask_cached.cache_clear()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def frame_indices(self) -> list[int]:
        """Sorted list of all prediction frame indices."""
        return sorted(self.frames.keys())

    @property
    def flagged_indices(self) -> list[int]:
        """Frame indices with non-empty QA flags."""
        return sorted(fi for fi, info in self.frames.items() if info["flags"])

    @property
    def pending_indices(self) -> list[int]:
        """Frame indices with PENDING curation status."""
        return sorted(
            fi
            for fi, status in self.curation.items()
            if status == CurationStatus.PENDING
        )

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filtered_indices(self) -> list[int]:
        """Return frame indices filtered by the current review_filter."""
        if self.review_filter == "flagged":
            return self.flagged_indices
        if self.review_filter == "pending":
            return self.pending_indices
        return self.frame_indices

    # ------------------------------------------------------------------
    # Frame info
    # ------------------------------------------------------------------

    def frame_info(self, fi: int) -> dict | None:
        """Return metadata dict for a frame index, or None."""
        return self.frames.get(fi)

    def mask_path(self, fi: int) -> Path | None:
        """Return path to the prediction mask PNG for a frame index."""
        fid = self._fi_to_fid.get(fi)
        if fid is None:
            return None
        p = self.predictions_dir / "SegmentationClass" / f"{fid}.png"
        return p if p.exists() else None

    def load_mask(self, fi: int) -> np.ndarray | None:
        """Load prediction mask as binary float32 array (LRU-cached)."""
        return self._load_mask_cached(fi)

    @functools.lru_cache(maxsize=64)
    def _load_mask_cached(self, fi: int) -> np.ndarray | None:
        p = self.mask_path(fi)
        if p is None:
            return None
        try:
            mask_rgb = np.array(Image.open(p))
            return np.any(mask_rgb > 0, axis=-1).astype(np.float32)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Curation
    # ------------------------------------------------------------------

    def mark_false_positive(self, fi: int) -> None:
        """Record that a predicted-positive frame actually has no tongue."""
        info = self.frames.get(fi)
        if info and info["qa"].get("area", 0) > 0:
            self.false_positives.add(fi)

    def mark_labeled(self, labeled_fis: set[int]) -> None:
        """Pre-mark frames that already have ground-truth labels as EDITED.

        Called at import time so that frames the user already annotated
        (in a previous session or earlier in this session) aren't shown
        as PENDING during review.
        """
        for fi in labeled_fis:
            if fi in self.curation and self.curation[fi] == CurationStatus.PENDING:
                self.curation[fi] = CurationStatus.EDITED

    def set_curation(self, fi: int, status: CurationStatus) -> None:
        """Set curation status for a frame."""
        if fi in self.curation:
            self.curation[fi] = status

    def curation_of(self, fi: int) -> CurationStatus:
        """Return curation status for a frame (default PENDING)."""
        return self.curation.get(fi, CurationStatus.PENDING)

    def accept_all_unflagged(self) -> int:
        """Accept all unflagged PENDING frames. Returns count accepted."""
        count = 0
        for fi, info in self.frames.items():
            if not info["flags"] and self.curation[fi] == CurationStatus.PENDING:
                self.curation[fi] = CurationStatus.ACCEPTED
                count += 1
        return count

    # ------------------------------------------------------------------
    # Flagged navigation
    # ------------------------------------------------------------------

    def next_flagged(self, current_fi: int) -> int | None:
        """Return next flagged frame index after current_fi, or None."""
        flagged = self.flagged_indices
        for fi in flagged:
            if fi > current_fi:
                return fi
        return None

    def prev_flagged(self, current_fi: int) -> int | None:
        """Return previous flagged frame index before current_fi, or None."""
        flagged = self.flagged_indices
        for fi in reversed(flagged):
            if fi < current_fi:
                return fi
        return None

    # ------------------------------------------------------------------
    # Summary / persistence
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Return curation progress summary."""
        total = len(self.frames)
        counts = {s: 0 for s in CurationStatus}
        for status in self.curation.values():
            counts[status] += 1
        return {
            "total": total,
            "pending": counts[CurationStatus.PENDING],
            "accepted": counts[CurationStatus.ACCEPTED],
            "rejected": counts[CurationStatus.REJECTED],
            "edited": counts[CurationStatus.EDITED],
            "flagged": len(self.flagged_indices),
            "false_positives": len(self.false_positives),
        }

    def curation_map(self) -> dict[str, str]:
        """Return {frame_id: status_value} for non-PENDING entries (for persistence)."""
        result: dict[str, str] = {}
        for fi, status in self.curation.items():
            if status != CurationStatus.PENDING:
                fid = self._fi_to_fid.get(fi)
                if fid is not None:
                    result[fid] = status.value
        return result

    def false_positive_ids(self) -> list[str]:
        """Return frame IDs of false positives (for persistence)."""
        return [
            self._fi_to_fid[fi]
            for fi in sorted(self.false_positives)
            if fi in self._fi_to_fid
        ]

    def restore_curation(
        self, curation_map: dict[str, str], false_positive_ids: list[str] | None = None
    ) -> None:
        """Restore curation from a saved {frame_id: status_value} dict."""
        for fid, status_str in curation_map.items():
            fi = self._fid_to_fi.get(fid)
            if fi is not None:
                try:
                    self.curation[fi] = CurationStatus(status_str)
                except ValueError:
                    pass
        if false_positive_ids:
            for fid in false_positive_ids:
                fi = self._fid_to_fi.get(fid)
                if fi is not None:
                    self.false_positives.add(fi)

    def accepted_frames(self) -> list[dict]:
        """Return list of {fi, frame_id, video_path, status} for ACCEPTED + EDITED frames."""
        result: list[dict] = []
        for fi in sorted(self.frames.keys()):
            status = self.curation.get(fi, CurationStatus.PENDING)
            if status in (CurationStatus.ACCEPTED, CurationStatus.EDITED):
                info = self.frames[fi]
                result.append(
                    {
                        "fi": fi,
                        "frame_id": info["frame_id"],
                        "video_path": info["video"],
                        "status": status.value,
                    }
                )
        return result
