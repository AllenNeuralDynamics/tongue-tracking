"""FrameCurator: single entry point for frame accept/reject/clear decisions.

Orchestrates cross-cutting concerns between VideoSession (state),
DatasetStore (I/O), and PredictionReview (status tracking).

Emits a ``curated`` signal after each Y/N/C action so that the UI
layer can refresh without knowing about modes or contexts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject, Signal

from .models import CurationStatus

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .dataset import DatasetStore
    from .session import VideoSession


@dataclass
class DisplayInfo:
    """Resolved mask display state for a single frame.

    ``mask_context`` and ``background_context`` are ``"label"`` (red,
    accepted/user-owned) or ``"prediction"`` (blue, proposed/unreviewed).
    The UI maps these to concrete colours.
    """

    mask: NDArray | None = None
    mask_context: str = "label"  # "label" | "prediction"
    background_mask: NDArray | None = None
    background_context: str = "label"


class FrameCurator(QObject):
    """Coordinates frame curation decisions across session and dataset.

    Owns the Y/N/C decision logic: determines the current context
    (review mode vs propagated frame vs normal), performs the appropriate
    action, navigates to the next frame, and emits ``curated`` so the
    UI can refresh.

    Lower-level methods (``accept``, ``reject``, ``clear``) are still
    available for callers that need direct control (e.g. batch operations,
    auto-accept on navigation).
    """

    curated = Signal(int, str)  # (frame_index, action: "accepted"/"rejected"/"cleared")

    def __init__(
        self,
        session: VideoSession,
        dataset: DatasetStore,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._dataset = dataset

    # ------------------------------------------------------------------
    # Mask resolution
    # ------------------------------------------------------------------

    def resolve_mask(self, fi: int) -> tuple[NDArray | None, bool]:
        """Determine the correct mask and whether it was user-edited.

        Priority:
            1. SAM2 current_mask (user-edited or propagated)
            2. Prediction mask from PredictionReview
            3. None

        Returns ``(mask, was_edited)`` where *was_edited* is True only
        when the SAM2 mask has interactive user prompts (not just propagated).
        """
        fs = self._session.sam2_frame_states.get(fi)
        if fs is not None and fs.current_mask is not None:
            return fs.current_mask, fs.has_user_prompts

        review = self._session.review
        if review is not None:
            mask = review.load_mask(fi)
            if mask is not None:
                return mask, False

        return None, False

    def resolve_display(self, fi: int) -> DisplayInfo:
        """Determine which masks to display and their visual context.

        Color convention:
            ``"label"``      — red: user-prompted SAM2 mask or dataset ground truth
            ``"prediction"`` — blue: propagated mask or prediction needing review

        When a proposed (blue) mask overlaps an existing dataset frame,
        both are returned so the UI can layer them (red underneath, blue on top).
        """
        session = self._session
        fs = session.sam2_frame_states.get(fi)
        in_review = session.review_mode and session.review is not None
        has_dataset = self._dataset.has_frame(fi, session.video_path)

        if fs is not None and fs.current_mask is not None:
            info = DisplayInfo(
                mask_context="label" if fs.has_user_prompts else "prediction"
            )
            if not fs.has_user_prompts and has_dataset:
                info.background_mask = self._dataset.load_mask(fi, session.video_path)
                info.background_context = "label"
            return info

        if in_review and session.review is not None:
            info = DisplayInfo(
                mask=session.review.load_mask(fi),
                mask_context="prediction",
            )
            if has_dataset:
                info.background_mask = self._dataset.load_mask(fi, session.video_path)
                info.background_context = "label"
            return info

        return DisplayInfo(
            mask=self._dataset.load_mask(fi, session.video_path),
            mask_context="label",
        )

    # ------------------------------------------------------------------
    # Low-level curation actions
    # ------------------------------------------------------------------

    def accept(self, fi: int) -> bool:
        """Accept a frame: update review curation (review mode) or save to
        canonical dataset (normal/propagated mode).

        In review mode the reviewed dataset is the staging area.  No data is
        written to the canonical dataset; that happens only on explicit merge.

        Returns True if the action was completed successfully.
        """
        session = self._session

        if session.review_mode and session.review is not None:
            review = session.review
            fs = session.sam2_frame_states.get(fi)
            # If the user placed SAM prompts, save the new mask to the reviewed
            # dataset so the staging area reflects the edited result.
            if fs is not None and fs.current_mask is not None and fs.has_user_prompts:
                frame_bgr = session.vm.get_frame(fi)
                if frame_bgr is not None:
                    review.save_reviewed_frame(fi, frame_bgr, fs.current_mask)
                status = CurationStatus.EDITED
            else:
                status = CurationStatus.ACCEPTED
            session.sam2_frame_states.pop(fi, None)
            session.set_curation(fi, status)
            review.persist_curation(fi, status)
            return True

        # Non-review mode: resolve mask and save to canonical dataset.
        mask, was_edited = self.resolve_mask(fi)
        if mask is None:
            return False

        frame_bgr = session.vm.get_frame(fi)
        if frame_bgr is None:
            return False

        self._dataset.save_frame(
            fi,
            session.video_path,
            frame_bgr,
            mask,
            session.crop_roi,
        )
        session.select_frame(fi)

        # Mask is now persisted to dataset — clean up SAM2 state
        session.sam2_frame_states.pop(fi, None)

        return True

    def reject(self, fi: int) -> bool:
        """Reject a frame.

        In review mode, only the reviewed dataset curation status is updated.
        The canonical dataset is untouched until merge.

        Returns True after processing (always succeeds).
        """
        session = self._session

        if session.review_mode and session.review is not None:
            session.set_curation(fi, CurationStatus.REJECTED)
            session.review.persist_curation(fi, CurationStatus.REJECTED)
            return True

        # Non-review mode: remove from canonical dataset.
        self._dataset.remove_frame(fi, session.video_path)
        session.deselect_frame(fi)
        return True

    def clear(self, fi: int) -> bool:
        """Clear the mask for a frame and mark it accepted.

        In review mode, writes a blank mask into the reviewed dataset so the
        staging area records a "no tongue" result.  The canonical dataset is
        not modified until merge.

        In normal mode, saves an empty mask to the canonical dataset.

        Returns True after processing (always succeeds).
        """
        session = self._session

        if session.review_mode and session.review is not None:
            review = session.review
            frame_bgr = session.vm.get_frame(fi)
            if frame_bgr is not None:
                review.save_reviewed_frame(fi, frame_bgr, None)
            # Update in-memory SAM2 state so the canvas shows the empty mask
            fs = session.get_or_create_frame_state(fi)
            fs.current_mask = np.zeros(
                (session.vm.height, session.vm.width), dtype=np.float32
            )
            fs.pos_points = []
            fs.neg_points = []
            fs.box = None
            session.set_curation(fi, CurationStatus.EDITED)
            review.persist_curation(fi, CurationStatus.EDITED)
            return True

        # Non-review mode: save empty mask to canonical dataset.
        frame_bgr = session.vm.get_frame(fi)
        if frame_bgr is not None:
            self._dataset.save_frame(
                fi,
                session.video_path,
                frame_bgr,
                None,
                session.crop_roi,
            )
        session.select_frame(fi)

        if session.review is not None:
            session.review.mark_false_positive(fi)

        # Set empty SAM2 state so the prediction mask doesn't reload on revisit
        fs = session.get_or_create_frame_state(fi)
        fs.current_mask = np.zeros(
            (session.vm.height, session.vm.width),
            dtype=np.float32,
        )
        fs.pos_points = []
        fs.neg_points = []
        fs.box = None

        return True

    def auto_accept_if_edited(self, fi: int) -> bool:
        """Accept the frame if it has SAM2 user prompts and is still PENDING.

        Called before navigation so that edited review frames are saved
        and removed from the pending list automatically.

        Returns True if the frame was accepted.
        """
        session = self._session
        if not session.review_mode or session.review is None:
            return False

        fs = session.sam2_frame_states.get(fi)
        if fs is None or not fs.has_user_prompts:
            return False

        if session.review.curation_of(fi) != CurationStatus.PENDING:
            return False

        return self.accept(fi)

    def accept_all_propagated(self) -> tuple[int, int]:
        """Batch-accept all propagated frames (normal mode only).

        Returns ``(exported_count, selected_count)``.
        """
        session = self._session
        if session.review_mode:
            return 0, 0

        propagated = session.frames_with_masks()
        if not propagated:
            return 0, 0

        roi = session.crop_roi
        exported = 0
        selected = 0

        for fi in propagated:
            if session.select_frame(fi):
                selected += 1
            fs = session.sam2_frame_states.get(fi)
            if fs is not None and fs.current_mask is not None:
                frame_bgr = session.vm.get_frame(fi)
                if frame_bgr is not None and self._dataset.save_frame(
                    fi,
                    session.video_path,
                    frame_bgr,
                    fs.current_mask,
                    roi,
                    defer_metadata=True,
                ):
                    exported += 1

        self._dataset.flush_metadata()

        # Clean up SAM2 states — masks are now persisted to disk
        for fi in propagated:
            session.sam2_frame_states.pop(fi, None)

        return exported, selected

    def reject_all_pending(self) -> int:
        """Batch-reject all PENDING review frames.

        Only updates curation status in the reviewed dataset.  The canonical
        dataset is never modified during review.

        Uses ``review.set_curation`` directly (bypassing
        ``session.set_curation`` which does per-frame inline nav removal)
        for batch efficiency.  Caller should rebuild nav indices afterward.

        Returns count of frames rejected.
        """
        session = self._session
        if session.review is None:
            return 0
        pending = list(session.review.pending_indices)
        for fi in pending:
            session.review.set_curation(fi, CurationStatus.REJECTED)
            session.review.persist_curation(fi, CurationStatus.REJECTED)
        if pending:
            session.curation_changed.emit()
        return len(pending)

    # ------------------------------------------------------------------
    # High-level Y/N/C dispatchers (own mode logic + navigation)
    # ------------------------------------------------------------------

    def _has_propagated_mask(self, fi: int) -> bool:
        """True if the frame has a SAM2 mask in memory (propagated or prompted)."""
        fs = self._session.sam2_frame_states.get(fi)
        return fs is not None and fs.current_mask is not None

    def _accept_propagated(self, fi: int) -> bool:
        """Accept a single propagated frame and clean up its SAM2 state."""
        if not self.accept(fi):
            return False
        self._session.sam2_frame_states.pop(fi, None)
        return True

    def _reject_propagated(self, fi: int) -> bool:
        """Reject a single propagated frame: discard SAM2 state only."""
        self._session.sam2_frame_states.pop(fi, None)
        return True

    def _advance(self) -> None:
        """Navigate to the next frame after a curation action."""
        session = self._session
        if session.review_mode:
            if session.review is not None and session.review.review_filter != "all":
                # set_curation already removed the curated frame from the nav
                # list and repositioned _current_frame_pos onto what was the
                # next frame.  Calling next_pending_frame() again would skip
                # that frame, so we just emit frame_changed for the new pos.
                fi = session.current_frame_index
                if fi is not None:
                    session.frame_changed.emit(fi)
            else:
                # "all" filter: frame is never removed from nav, so we do
                # need to actually advance.
                session.next_pending_frame()
        elif session.only_propagated:
            session.rebuild_nav_indices()
        else:
            session.next_frame()

    def curation_accept(self, fi: int) -> None:
        """Handle Y key: accept in review or propagated mode."""
        session = self._session
        if session.review_mode and session.review is not None:
            if self.accept(fi):
                self._advance()
                self.curated.emit(fi, "accepted")
        elif self._has_propagated_mask(fi):
            if self._accept_propagated(fi):
                self._advance()
                self.curated.emit(fi, "accepted")

    def curation_reject(self, fi: int) -> None:
        """Handle N key: reject in review or propagated mode."""
        session = self._session
        if session.review_mode and session.review is not None:
            self.reject(fi)
            self._advance()
            self.curated.emit(fi, "rejected")
        elif self._has_propagated_mask(fi):
            self._reject_propagated(fi)
            self._advance()
            self.curated.emit(fi, "rejected")

    def curation_clear(self, fi: int) -> bool:
        """Handle C key / Clear Mask button: clear mask in review or propagated mode.

        Returns True if handled (review or propagated), False if the
        caller should fall through to normal-mode "clear prompts" behavior.
        """
        session = self._session
        if session.review_mode and session.review is not None:
            self.clear(fi)
            self._advance()
            self.curated.emit(fi, "cleared")
            return True
        if self._has_propagated_mask(fi):
            self.clear(fi)
            # Pop the SAM2 state — no prediction to guard against in propagation
            session.sam2_frame_states.pop(fi, None)
            self._advance()
            self.curated.emit(fi, "cleared")
            return True
        return False

    def review_redo_with_sam(self, fi: int) -> bool:
        """Save the current SAM2 mask into the reviewed dataset and mark accepted.

        Only works when in review mode and a SAM2 mask is present in memory.
        Does not copy to the canonical dataset—that happens only on merge.

        Returns True if the mask was saved successfully.
        """
        session = self._session
        if not (session.review_mode and session.review is not None):
            return False
        fs = session.sam2_frame_states.get(fi)
        if fs is None or fs.current_mask is None:
            return False
        review = session.review
        frame_bgr = session.vm.get_frame(fi)
        if frame_bgr is not None:
            review.save_reviewed_frame(fi, frame_bgr, fs.current_mask)
        session.sam2_frame_states.pop(fi, None)
        session.set_curation(fi, CurationStatus.EDITED)
        review.persist_curation(fi, CurationStatus.EDITED)
        return True

    def curation_redo_with_sam(self, fi: int) -> None:
        """Redo With SAM button: save SAM mask to reviewed dataset, advance."""
        if self.review_redo_with_sam(fi):
            self._advance()
            self.curated.emit(fi, "accepted")

    def review_clear_mask_only(self, fi: int) -> bool:
        """Clear Mask button: blank the mask in the reviewed dataset but do NOT
        change the curation status or advance.  The user must accept explicitly.

        Returns True if the mask was cleared.
        """
        session = self._session
        if not (session.review_mode and session.review is not None):
            return False
        review = session.review
        frame_bgr = session.vm.get_frame(fi)
        if frame_bgr is not None:
            review.save_reviewed_frame(fi, frame_bgr, None)
        # Update in-memory SAM2 state so the canvas shows the empty mask
        fs = session.get_or_create_frame_state(fi)
        fs.current_mask = np.zeros(
            (session.vm.height, session.vm.width), dtype=np.float32
        )
        fs.pos_points = []
        fs.neg_points = []
        fs.box = None
        return True
