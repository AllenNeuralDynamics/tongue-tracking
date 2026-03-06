"""BatchWorker: run SAM2 propagation off the main thread."""

from __future__ import annotations

import traceback
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QThread, Signal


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
    max_frames: int
    quality_threshold: float = 0.0


# ======================================================================
# Worker
# ======================================================================


class BatchWorker(QThread):
    """Runs SAM2 propagation on a background thread.

    Signals (all queued to the main thread):
        progress(current, total, description)
        mask_ready(fi, mask)
        finished(count)
        error(message)
    """

    progress = Signal(int, int, str)
    mask_ready = Signal(int, object)
    finished = Signal(int)
    error = Signal(str)

    def __init__(self, job: PropagateJob, parent=None) -> None:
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
            count = self._run_propagate(self._job)
            self.finished.emit(count)
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))

    # ------------------------------------------------------------------
    # Propagation (sequential — each frame depends on previous mask)
    # ------------------------------------------------------------------

    def _run_propagate(self, job: PropagateJob) -> int:
        count = 0

        def on_frame(fi: int, mask: np.ndarray, score: float) -> bool:
            nonlocal count
            if self._cancelled:
                return False
            if job.quality_threshold > 0 and score < job.quality_threshold:
                return False
            self.progress.emit(
                count,
                job.max_frames,
                f"Propagating to frame {fi + 1} (score {score:.2f})...",
            )
            self.mask_ready.emit(fi, mask)
            count += 1
            return True

        job.predictor.propagate_video(
            seed_frame_idx=job.seed_fi,
            seed_mask=job.seed_mask,
            max_frames=job.max_frames,
            on_frame=on_frame,
        )
        return count
