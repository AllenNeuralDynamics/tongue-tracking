"""BatchWorker: run SAM2 inference and frame reads off the main thread."""

from __future__ import annotations

import traceback
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QThread, Signal

from .dataset import DatasetStore
from .models import CropROI, SAM2FrameState
from .review import PredictionReview
from .video import VideoManager


# ======================================================================
# Job descriptors
# ======================================================================


@dataclass
class PropagateJob:
    """Sequential SAM2 propagation from a seed frame forward."""

    predictor: object  # SAM2Predictor
    video_path: str
    seed_fi: int
    seed_mask: object  # np.ndarray — mask of the seed frame
    seed_fs: SAM2FrameState  # prompts for the seed frame (frame 0 only)
    max_frames: int
    total_video_frames: int


@dataclass
class RefreshJob:
    """Re-run SAM2 prediction for each (fi, prompts) pair independently."""

    predictor: object  # SAM2Predictor
    video_path: str
    frames: list[tuple[int, SAM2FrameState]]  # (fi, prompts)


@dataclass
class ExportJob:
    """Read frames + load masks off-thread; main thread writes to disk."""

    video_path: str
    frame_indices: list[int]
    frame_states: dict[int, SAM2FrameState]
    crop_roi: CropROI | None
    dataset: DatasetStore  # for load_mask (read-only)


@dataclass
class ReviewExportJob:
    """Export accepted predictions to the training dataset."""

    video_path: str
    entries: list[dict]  # [{fi, frame_id, video_path, status}, ...]
    frame_states: dict[int, SAM2FrameState]
    crop_roi: CropROI | None
    review: PredictionReview  # for load_mask (read-only)
    dataset: DatasetStore  # for has_frame check (read-only)


# ======================================================================
# Worker
# ======================================================================

Job = PropagateJob | RefreshJob | ExportJob | ReviewExportJob


class BatchWorker(QThread):
    """Runs batch SAM2 / export work on a background thread.

    Signals (all queued to the main thread):
        progress(current, total, description)
        mask_ready(fi, mask)          — propagate / refresh
        frame_ready(fi, frame_bgr, mask, roi)  — export
        finished(count)
        error(message)
    """

    progress = Signal(int, int, str)
    mask_ready = Signal(int, object)
    frame_ready = Signal(int, object, object, object)
    finished = Signal(int)
    error = Signal(str)

    def __init__(self, job: Job, parent=None) -> None:
        super().__init__(parent)
        self._job = job
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    # ------------------------------------------------------------------
    # QThread entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            if isinstance(self._job, PropagateJob):
                count = self._run_propagate(self._job)
            elif isinstance(self._job, RefreshJob):
                count = self._run_refresh(self._job)
            elif isinstance(self._job, ExportJob):
                count = self._run_export(self._job)
            elif isinstance(self._job, ReviewExportJob):
                count = self._run_review_export(self._job)
            else:
                self.error.emit(f"Unknown job type: {type(self._job)}")
                return
            self.finished.emit(count)
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))

    # ------------------------------------------------------------------
    # Propagation (sequential — each frame depends on previous mask)
    # ------------------------------------------------------------------

    def _run_propagate(self, job: PropagateJob) -> int:
        predictor = job.predictor
        prev_mask = job.seed_mask
        count = 0

        for i in range(job.max_frames):
            if self._cancelled:
                break

            next_fi = job.seed_fi + i + 1
            if next_fi >= job.total_video_frames:
                break

            self.progress.emit(i, job.max_frames, f"Propagating to frame {next_fi + 1}...")

            if prev_mask is None:
                break

            # Only use explicit prompts for the first iteration
            if i == 0:
                fs = job.seed_fs
                box = np.array(fs.box) if fs.box is not None else None
                pos_points = np.array(fs.pos_points) if fs.pos_points else None
                neg_points = np.array(fs.neg_points) if fs.neg_points else None
            else:
                box = None
                pos_points = None
                neg_points = None

            mask = predictor.predict_frame(
                next_fi, box=box, pos_points=pos_points, neg_points=neg_points
            )

            self.mask_ready.emit(next_fi, mask)
            prev_mask = mask
            count += 1

        return count

    # ------------------------------------------------------------------
    # Refresh (independent per frame)
    # ------------------------------------------------------------------

    def _run_refresh(self, job: RefreshJob) -> int:
        total = len(job.frames)
        count = 0

        for i, (fi, fs) in enumerate(job.frames):
            if self._cancelled:
                break

            self.progress.emit(i, total, f"Frame {fi + 1} ({i + 1}/{total})...")

            box = np.array(fs.box) if fs.box is not None else None
            pos_points = np.array(fs.pos_points) if fs.pos_points else None
            neg_points = np.array(fs.neg_points) if fs.neg_points else None

            try:
                mask = job.predictor.predict_frame(
                    fi, box=box, pos_points=pos_points, neg_points=neg_points
                )
                self.mask_ready.emit(fi, mask)
                count += 1
            except Exception as e:
                print(f"Failed prediction for frame {fi}: {e}")

        return count

    # ------------------------------------------------------------------
    # Export (read frames + masks off-thread, emit for main-thread save)
    # ------------------------------------------------------------------

    def _run_export(self, job: ExportJob) -> int:
        vm = VideoManager(job.video_path)
        total = len(job.frame_indices)
        count = 0

        try:
            for i, fi in enumerate(job.frame_indices):
                if self._cancelled:
                    break

                self.progress.emit(i, total, f"Exporting frame {fi + 1}...")

                # Resolve mask: in-memory first, then disk
                mask = None
                fs = job.frame_states.get(fi)
                if fs is not None:
                    if fs.current_mask is not None:
                        mask = fs.current_mask
                    else:
                        loaded = job.dataset.load_mask(fi, job.video_path)
                        if loaded is not None:
                            mask = loaded

                frame_bgr = vm.get_frame(fi)
                self.frame_ready.emit(fi, frame_bgr, mask, job.crop_roi)
                count += 1
        finally:
            vm.release()

        return count

    # ------------------------------------------------------------------
    # Review export (read frames + resolve masks for accepted predictions)
    # ------------------------------------------------------------------

    def _run_review_export(self, job: ReviewExportJob) -> int:
        vm = VideoManager(job.video_path)
        total = len(job.entries)
        count = 0

        try:
            for i, entry in enumerate(job.entries):
                if self._cancelled:
                    break

                fi = entry["fi"]
                video_path = entry["video_path"]

                self.progress.emit(i, total, f"Exporting frame {fi + 1}...")

                # Skip frames already in dataset
                if job.dataset.has_frame(fi, video_path):
                    continue

                frame_bgr = vm.get_frame(fi)
                if frame_bgr is None:
                    continue

                # Prefer SAM2-edited mask, fall back to prediction mask
                mask = None
                fs = job.frame_states.get(fi)
                if fs is not None and fs.current_mask is not None:
                    mask = fs.current_mask
                else:
                    mask = job.review.load_mask(fi)

                self.frame_ready.emit(fi, frame_bgr, mask, job.crop_roi)
                count += 1
        finally:
            vm.release()

        return count
