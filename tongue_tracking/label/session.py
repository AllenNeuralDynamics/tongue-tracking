"""VideoSession: per-video domain state with Qt signal notifications."""

from __future__ import annotations

import bisect
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import label as _ndimage_label

if TYPE_CHECKING:
    from numpy.typing import NDArray

from PySide6.QtCore import QObject, QThread, Signal

from .models import Annotation, CropROI, CurationStatus, SAM2FrameState
from .review import PredictionReview
from .video import VideoManager

_UNDO_LIMIT = 100


def _keep_largest_component(mask: NDArray) -> NDArray:
    """Keep only the largest connected component in a binary mask."""
    binary = (mask > 0).astype(np.uint8)
    labeled, n = _ndimage_label(binary)  # type: ignore[misc]
    if n <= 1:
        return mask
    # Find the label with the most pixels
    largest = int(np.argmax(np.bincount(labeled.ravel())[1:]) + 1)
    return (mask * (labeled == largest)).astype(mask.dtype)


@dataclass
class UndoEntry:
    """Snapshot of a single frame's SAM2 state before/after a mutation."""

    frame_index: int
    old_state: SAM2FrameState | None  # None = no state existed
    new_state: SAM2FrameState | None  # None = state was deleted


class UndoManager:
    """Simple undo/redo stack for SAM2 prompt edits."""

    def __init__(self) -> None:
        self._undo: list[UndoEntry] = []
        self._redo: list[UndoEntry] = []

    def record(self, entry: UndoEntry) -> None:
        self._undo.append(entry)
        if len(self._undo) > _UNDO_LIMIT:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self) -> UndoEntry | None:
        if not self._undo:
            return None
        entry = self._undo.pop()
        self._redo.append(entry)
        return entry

    def redo(self) -> UndoEntry | None:
        if not self._redo:
            return None
        entry = self._redo.pop()
        self._undo.append(entry)
        return entry


class _DecodeWorker(QThread):
    """Background thread that decodes video frames for navigation display.

    Owns a private ``VideoManager`` so decoding never touches the main thread's
    capture object.  The worker sleeps on a ``threading.Event`` and wakes when
    ``request()`` is called.  If a new request arrives while a decode is in
    progress, the worker picks up the latest target on its next iteration,
    effectively coalescing rapid scrub events.
    """

    frame_decoded = Signal(int, object)  # (frame_index, bgr_ndarray)

    def __init__(self, video_path: str) -> None:
        super().__init__()
        self._video_path = video_path
        self._target_fi: int | None = None
        self._wake = threading.Event()
        self._stop = False
        self._lock = threading.Lock()

    # -- public (called from main thread) ----------------------------------

    def request(self, fi: int) -> None:
        """Request decode of *fi*.  Supersedes any pending request."""
        with self._lock:
            self._target_fi = fi
        self._wake.set()

    def shutdown(self) -> None:
        """Signal the worker to exit and wait for it to finish."""
        self._stop = True
        self._wake.set()
        self.wait()

    # -- QThread entry point -----------------------------------------------

    def run(self) -> None:  # noqa: D401
        vm = VideoManager(self._video_path)
        try:
            while True:
                self._wake.wait()
                if self._stop:
                    break
                self._wake.clear()

                # Grab the latest requested frame index.
                with self._lock:
                    fi = self._target_fi
                    self._target_fi = None

                if fi is None:
                    continue

                try:
                    frame = vm.get_frame(fi)
                except Exception:
                    continue

                # Check for staleness *after* decode.
                with self._lock:
                    if self._target_fi is not None:
                        # A newer request arrived while we were decoding —
                        # skip emitting this result and loop immediately.
                        continue

                self.frame_decoded.emit(fi, frame)
        finally:
            vm.release()


class VideoSession(QObject):
    """Encapsulates all mutable state for a single open video.

    Every mutation method emits the appropriate signal so that the UI
    layer can react without polling.
    """

    # Navigation
    frame_changed = Signal(int)  # current frame index
    nav_indices_changed = Signal(int)  # count of subsampled indices

    # Selected frames
    selected_frames_changed = Signal()

    # Crop ROI
    crop_roi_changed = Signal(object)  # CropROI | None

    # Annotations
    annotations_changed = Signal()

    # SAM2
    sam2_frame_updated = Signal(int)  # frame index whose state changed
    sam2_mask_produced = Signal(int, object)  # frame_idx, mask

    # Async frame decode (emitted by the background decode worker)
    frame_decoded = Signal(int, object)  # (frame_index, bgr_ndarray)

    # Prediction review
    curation_changed = Signal()

    def __init__(self, video_path: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._vm = VideoManager(video_path)

        # Background decode worker for navigation display
        self._decode_worker = _DecodeWorker(video_path)
        self._decode_worker.frame_decoded.connect(self.frame_decoded)
        self._decode_worker.start()

        # Navigation state
        self._subsampled_indices: list[int] = list(range(self._vm.total_frames))
        self._current_frame_pos: int = 0
        self._only_selected_frames: bool = False
        self._only_propagated: bool = False

        # Selected frames (sorted frame indices marked for export)
        self._selected_frames: list[int] = []

        # Crop ROI
        self._crop_roi: CropROI | None = None

        # Annotations
        self._annotations: list[Annotation] = []

        # SAM2 per-frame state
        self._sam2_frame_states: dict[int, SAM2FrameState] = {}
        self._undo_mgr = UndoManager()

        # Prediction review
        self._review: PredictionReview | None = None
        self._review_mode: bool = False

    # ------------------------------------------------------------------
    # Properties (read-only)
    # ------------------------------------------------------------------

    @property
    def video_path(self) -> str:
        return self._video_path

    @property
    def vm(self) -> VideoManager:
        return self._vm

    @property
    def subsampled_indices(self) -> list[int]:
        return self._subsampled_indices

    @property
    def current_frame_pos(self) -> int:
        return self._current_frame_pos

    @property
    def current_frame_index(self) -> int | None:
        if not self._subsampled_indices:
            return None
        if 0 <= self._current_frame_pos < len(self._subsampled_indices):
            return self._subsampled_indices[self._current_frame_pos]
        return None

    @property
    def only_selected_frames(self) -> bool:
        return self._only_selected_frames

    @property
    def only_propagated(self) -> bool:
        return self._only_propagated

    @property
    def selected_frames(self) -> list[int]:
        return self._selected_frames

    @property
    def crop_roi(self) -> CropROI | None:
        return self._crop_roi

    @property
    def annotations(self) -> list[Annotation]:
        return self._annotations

    @property
    def sam2_frame_states(self) -> dict[int, SAM2FrameState]:
        return self._sam2_frame_states

    # ------------------------------------------------------------------
    # Prediction review
    # ------------------------------------------------------------------

    @property
    def has_predictions(self) -> bool:
        return self._review is not None

    @property
    def review(self) -> PredictionReview | None:
        return self._review

    @property
    def review_mode(self) -> bool:
        return self._review is not None and self._review_mode

    def import_predictions(
        self,
        predictions_dir: Path,
        labeled_fis: set[int] | None = None,
        *,
        review_mode: bool = True,
    ) -> int:
        """Load predictions and optionally enter review mode. Returns frame count.

        *labeled_fis*, if provided, is the set of frame indices that already
        have ground-truth labels.  These are pre-marked EDITED so the user
        doesn't re-review them.

        When *review_mode* is False, predictions are loaded but navigation
        stays in normal mode (useful for workspace restore).
        """
        self._review = PredictionReview(predictions_dir)
        if labeled_fis:
            self._review.mark_labeled(labeled_fis)
        self._review_mode = review_mode
        if self._crop_roi is None and self._review.roi is not None:
            self.set_crop_roi(CropROI(**self._review.roi))
        elif self._crop_roi is not None and self._review.roi is None:
            self._review.backfill_roi(self._crop_roi.model_dump())
        self.rebuild_nav_indices()
        return len(self._review.frame_indices)

    def clear_predictions(self) -> None:
        """Remove prediction state and exit review mode."""
        self._review = None
        self._review_mode = False
        self.rebuild_nav_indices()

    def set_review_mode(self, enabled: bool) -> None:
        """Toggle between review mode and normal mode."""
        if enabled and self._review is None:
            return
        self._review_mode = enabled
        self.rebuild_nav_indices()

    def set_review_filter(self, mode: str) -> None:
        if self._review is not None:
            self._review.review_filter = mode
            self.rebuild_nav_indices()

    def set_curation(self, fi: int, status: CurationStatus) -> None:
        if self._review is not None:
            self._review.set_curation(fi, status)
            # Remove the frame from the nav list if it no longer matches the filter
            if (
                self._review_mode
                and self._review.review_filter != "all"
                and fi in self._subsampled_indices
            ):
                pos = self._subsampled_indices.index(fi)
                self._subsampled_indices.remove(fi)
                if self._subsampled_indices:
                    if pos < self._current_frame_pos:
                        # Removed a frame before current — shift back
                        self._current_frame_pos -= 1
                    elif pos == self._current_frame_pos:
                        # Removed the current frame — clamp to list bounds
                        self._current_frame_pos = min(
                            pos, len(self._subsampled_indices) - 1
                        )
                    # pos > current_frame_pos: no adjustment needed
                else:
                    self._current_frame_pos = 0
                self.nav_indices_changed.emit(len(self._subsampled_indices))
            self.curation_changed.emit()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def navigate_to_pos(self, pos: int) -> None:
        """Navigate to a position in the subsampled indices."""
        if pos < 0 or pos >= len(self._subsampled_indices):
            return
        if self._current_frame_pos == pos:
            return
        self._current_frame_pos = pos
        fi = self._subsampled_indices[pos]
        self.frame_changed.emit(fi)

    def navigate_to_frame(self, fi: int) -> bool:
        """Navigate to a specific frame index. Returns True if found."""
        try:
            pos = self._subsampled_indices.index(fi)
        except ValueError:
            return False
        self._current_frame_pos = pos
        self.frame_changed.emit(fi)
        return True

    def prev_frame(self) -> None:
        if self._current_frame_pos > 0:
            self._current_frame_pos -= 1
            fi = self._subsampled_indices[self._current_frame_pos]
            self.frame_changed.emit(fi)

    def next_frame(self) -> None:
        if self._current_frame_pos < len(self._subsampled_indices) - 1:
            self._current_frame_pos += 1
            fi = self._subsampled_indices[self._current_frame_pos]
            self.frame_changed.emit(fi)

    def next_pending_frame(self) -> bool:
        """Advance to the next PENDING frame in the current nav list.

        Returns True if a pending frame was found, False otherwise.
        Falls back to normal next_frame if not in review mode.
        """
        if self._review is None or not self._review_mode:
            self.next_frame()
            return True
        from .models import CurationStatus

        for pos in range(self._current_frame_pos + 1, len(self._subsampled_indices)):
            fi = self._subsampled_indices[pos]
            if self._review.curation_of(fi) == CurationStatus.PENDING:
                self._current_frame_pos = pos
                self.frame_changed.emit(fi)
                return True
        return False

    def set_only_selected_frames(self, enabled: bool) -> bool:
        """Toggle between all frames and selected-frames-only navigation.

        Returns False if enabling with no selected frames.
        """
        if enabled and not self._selected_frames:
            return False
        self._only_selected_frames = enabled
        self.rebuild_nav_indices()
        return True

    def set_only_propagated(self, enabled: bool) -> bool:
        """Toggle navigation to only propagated frames (frames with SAM2 masks).

        Returns False if enabling with no propagated frames.
        """
        if enabled and not self.frames_with_masks():
            return False
        self._only_propagated = enabled
        self.rebuild_nav_indices()
        return True

    # ------------------------------------------------------------------
    # Selected frames
    # ------------------------------------------------------------------

    def select_frame(self, fi: int) -> bool:
        """Add a frame index to the selected frames. Returns True if newly added."""
        if fi in self._selected_frames:
            return False
        self._selected_frames.append(fi)
        self._selected_frames.sort()
        self.selected_frames_changed.emit()
        if self._only_selected_frames:
            self.rebuild_nav_indices()
        return True

    def deselect_frame(self, fi: int) -> bool:
        """Remove a frame index from selected frames. Returns True if removed."""
        if fi not in self._selected_frames:
            return False
        self._selected_frames.remove(fi)
        self.selected_frames_changed.emit()
        if self._only_selected_frames:
            self.rebuild_nav_indices()
        return True

    def set_selected_frames(self, frames: list[int]) -> None:
        """Replace the entire selected frames list."""
        self._selected_frames = sorted(frames)
        self.selected_frames_changed.emit()
        if self._only_selected_frames:
            self.rebuild_nav_indices()

    def auto_add_frames(self, method: str, param: int) -> int:
        """Add frames automatically. Returns count of frames added."""
        existing = set(self._selected_frames)
        total_frames = self._vm.total_frames

        if method == "Random":
            available = [i for i in range(total_frames) if i not in existing]
            if not available:
                return 0
            count = min(param, len(available))
            new_frames = random.sample(available, count)
        else:  # Slice
            new_frames = [i for i in range(0, total_frames, param) if i not in existing]
            if not new_frames:
                return 0

        self._selected_frames.extend(new_frames)
        self._selected_frames.sort()
        self.selected_frames_changed.emit()
        if self._only_selected_frames:
            self.rebuild_nav_indices()
        return len(new_frames)

    # ------------------------------------------------------------------
    # Crop ROI
    # ------------------------------------------------------------------

    def set_crop_roi(self, roi: CropROI) -> None:
        self._crop_roi = roi
        self.crop_roi_changed.emit(roi)

    def clear_crop_roi(self) -> None:
        self._crop_roi = None
        self.crop_roi_changed.emit(None)

    # ------------------------------------------------------------------
    # Annotations
    # ------------------------------------------------------------------

    def add_annotation(self, ann: Annotation) -> None:
        self._annotations.append(ann)
        self.annotations_changed.emit()

    def remove_annotation(self, idx: int) -> Annotation | None:
        if 0 <= idx < len(self._annotations):
            removed = self._annotations.pop(idx)
            self.annotations_changed.emit()
            return removed
        return None

    def set_annotations(self, anns: list[Annotation]) -> None:
        self._annotations = list(anns)
        self.annotations_changed.emit()

    # ------------------------------------------------------------------
    # SAM2 frame state
    # ------------------------------------------------------------------

    def get_or_create_frame_state(self, fi: int) -> SAM2FrameState:
        if fi not in self._sam2_frame_states:
            self._sam2_frame_states[fi] = SAM2FrameState()
        return self._sam2_frame_states[fi]

    def _snapshot(self, fi: int) -> SAM2FrameState | None:
        """Deep-copy the frame state (without mask) for undo, or None."""
        fs = self._sam2_frame_states.get(fi)
        if fs is None:
            return None
        copy = fs.model_copy(deep=True)
        copy.current_mask = None
        return copy

    def add_point(self, fi: int, x: float, y: float, negative: bool = False) -> None:
        before = self._snapshot(fi)
        fs = self.get_or_create_frame_state(fi)
        if negative:
            fs.neg_points.append((x, y))
        else:
            fs.pos_points.append((x, y))
        after = self._snapshot(fi)
        self._undo_mgr.record(UndoEntry(fi, before, after))
        self.sam2_frame_updated.emit(fi)

    def remove_nearby_point(
        self, fi: int, x: float, y: float, threshold: float = 15.0
    ) -> bool:
        """Remove the nearest point within *threshold* pixels. Returns True if removed."""
        fs = self._sam2_frame_states.get(fi)
        if fs is None:
            return False
        import math

        before = self._snapshot(fi)
        for pts_list in [fs.pos_points, fs.neg_points]:
            for i, pt in enumerate(pts_list):
                if math.sqrt((x - pt[0]) ** 2 + (y - pt[1]) ** 2) < threshold:
                    pts_list.pop(i)
                    # If no prompts remain, clear the entire SAM2 state
                    if not fs.has_user_prompts:
                        fs.current_mask = None
                        fs.box = None
                    after = self._snapshot(fi)
                    self._undo_mgr.record(UndoEntry(fi, before, after))
                    self.sam2_frame_updated.emit(fi)
                    return True
        return False

    def set_box(self, fi: int, box: list[float]) -> None:
        before = self._snapshot(fi)
        fs = self.get_or_create_frame_state(fi)
        fs.box = box
        after = self._snapshot(fi)
        self._undo_mgr.record(UndoEntry(fi, before, after))
        self.sam2_frame_updated.emit(fi)

    def set_frame_mask(self, fi: int, mask: NDArray | None) -> None:
        fs = self.get_or_create_frame_state(fi)
        fs.current_mask = _keep_largest_component(mask) if mask is not None else None
        self.sam2_frame_updated.emit(fi)
        self.sam2_mask_produced.emit(fi, fs.current_mask)

    def clear_frame_prompts(self, fi: int) -> None:
        fs = self._sam2_frame_states.get(fi)
        if fs is not None:
            before = self._snapshot(fi)
            fs.box = None
            fs.pos_points = []
            fs.neg_points = []
            fs.current_mask = None
            after = self._snapshot(fi)
            self._undo_mgr.record(UndoEntry(fi, before, after))
            self.sam2_frame_updated.emit(fi)

    def clear_all_propagated(self) -> list[int]:
        """Clear masks from all frames. Returns list of frame indices cleared."""
        cleared = []
        for fi, fs in list(self._sam2_frame_states.items()):
            if fs.current_mask is not None:
                fs.current_mask = None
                cleared.append(fi)
        return cleared

    def delete_frame_state(self, fi: int) -> bool:
        """Remove SAM2 state for a frame entirely. Returns True if removed."""
        if fi in self._sam2_frame_states:
            before = self._snapshot(fi)
            del self._sam2_frame_states[fi]
            self._undo_mgr.record(UndoEntry(fi, before, None))
            self.sam2_frame_updated.emit(fi)
            return True
        return False

    def undo(self) -> int | None:
        """Undo the last SAM2 prompt mutation. Returns affected frame index."""
        entry = self._undo_mgr.undo()
        if entry is None:
            return None
        self._restore_state(entry.frame_index, entry.old_state)
        return entry.frame_index

    def redo(self) -> int | None:
        """Redo the last undone SAM2 prompt mutation. Returns affected frame index."""
        entry = self._undo_mgr.redo()
        if entry is None:
            return None
        self._restore_state(entry.frame_index, entry.new_state)
        return entry.frame_index

    def _restore_state(self, fi: int, state: SAM2FrameState | None) -> None:
        """Replace frame state from an undo/redo snapshot and notify."""
        if state is None:
            self._sam2_frame_states.pop(fi, None)
        else:
            restored = state.model_copy(deep=True)
            restored.current_mask = None
            self._sam2_frame_states[fi] = restored
        self.sam2_frame_updated.emit(fi)

    def frames_with_masks(self) -> list[int]:
        """Return sorted frame indices that have a current mask."""
        return sorted(
            fi
            for fi, fs in self._sam2_frame_states.items()
            if fs.current_mask is not None
        )

    def frames_with_prompts(self) -> list[int]:
        """Return sorted frame indices that have user prompts."""
        return sorted(
            fi for fi, fs in self._sam2_frame_states.items() if fs.has_user_prompts
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def rebuild_nav_indices(self) -> None:
        """Rebuild subsampled_indices from the current mode.

        Single source of truth that eliminates duplicated slider/spinbox/label
        update boilerplate.  Preserves the currently viewed frame (or snaps to
        the nearest frame) when the index list changes.
        """
        # Remember which frame we're on before rebuilding
        old_fi = None
        if self._subsampled_indices and self._current_frame_pos < len(
            self._subsampled_indices
        ):
            old_fi = self._subsampled_indices[self._current_frame_pos]

        if self._review_mode and self._review is not None:
            self._subsampled_indices = self._review.filtered_indices()
        elif self._only_propagated:
            self._subsampled_indices = self.frames_with_masks()
        elif self._only_selected_frames and self._selected_frames:
            self._subsampled_indices = sorted(self._selected_frames)
        else:
            self._subsampled_indices = list(range(self._vm.total_frames))

        # Restore position: exact match or nearest frame
        if old_fi is not None and self._subsampled_indices:
            pos = bisect.bisect_left(self._subsampled_indices, old_fi)
            if (
                pos < len(self._subsampled_indices)
                and self._subsampled_indices[pos] == old_fi
            ):
                self._current_frame_pos = pos
            else:
                # Snap to nearest neighbour
                if pos >= len(self._subsampled_indices):
                    pos = len(self._subsampled_indices) - 1
                elif pos > 0:
                    before = self._subsampled_indices[pos - 1]
                    after = self._subsampled_indices[pos]
                    if abs(old_fi - before) <= abs(old_fi - after):
                        pos -= 1
                self._current_frame_pos = pos
        elif self._subsampled_indices:
            self._current_frame_pos = 0

        self.nav_indices_changed.emit(len(self._subsampled_indices))

        # Emit frame_changed so the UI updates the displayed frame
        if self._subsampled_indices:
            fi = self._subsampled_indices[self._current_frame_pos]
            self.frame_changed.emit(fi)

    def request_frame(self, fi: int) -> None:
        """Request an async frame decode for navigation display.

        The result arrives via the ``frame_decoded`` signal.
        """
        self._decode_worker.request(fi)

    def release(self) -> None:
        """Release the underlying video capture."""
        self._decode_worker.shutdown()
        self._vm.release()
