"""AppModel: global application state with Qt signal notifications."""

from __future__ import annotations

import json
import os
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

from .io import load_roi_json, save_roi_json
from .models import Annotation, CropROI, SAM2FrameState
from .session import VideoSession

if TYPE_CHECKING:
    from ..sam2_model import SAM2Predictor


class VizSettings:
    """Plain container for visualization toggles."""

    __slots__ = (
        "show_sam_points",
        "show_sam_masks",
        "sam_mask_alpha",
        "roi_hidden",
        "sam2_draw_box_mode",
        "show_annotations",
    )

    def __init__(self) -> None:
        self.show_sam_points: bool = True
        self.show_sam_masks: bool = True
        self.sam_mask_alpha: float = 0.4
        self.roi_hidden: bool = False
        self.sam2_draw_box_mode: bool = False
        self.show_annotations: bool = True


class AppModel(QObject):
    """Owns sessions, SAM2 predictor, viz settings, and workspace persistence."""

    session_added = Signal(int)  # index of new session
    session_removed = Signal(int)  # index that was removed
    active_session_changed = Signal(object)  # VideoSession | None
    sam2_enabled_changed = Signal(bool)  # predictor loaded/unloaded
    viz_changed = Signal()  # any viz setting toggled

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sessions: list[VideoSession] = []
        self._active_index: int | None = None
        self._sam2_predictor: SAM2Predictor | None = None
        self.viz = VizSettings()

        # Load persisted ROIs
        self._persisted_rois: dict[str, CropROI] = load_roi_json()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def sessions(self) -> list[VideoSession]:
        return self._sessions

    @property
    def active_index(self) -> int | None:
        return self._active_index

    @property
    def active_session(self) -> VideoSession | None:
        if self._active_index is not None and 0 <= self._active_index < len(
            self._sessions
        ):
            return self._sessions[self._active_index]
        return None

    @property
    def sam2_predictor(self) -> SAM2Predictor | None:
        return self._sam2_predictor

    @property
    def video_paths(self) -> list[str]:
        return [s.video_path for s in self._sessions]

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def add_session(self, video_path: str) -> VideoSession | None:
        """Create a new session for *video_path*, apply persisted ROI.

        Returns None if the video is already loaded.
        The path is stored relative to cwd for portability.
        """
        video_path = os.path.relpath(video_path)
        if any(s.video_path == video_path for s in self._sessions):
            return None
        session = VideoSession(video_path, parent=self)
        # Apply persisted ROI if available — try relative key first, then
        # resolve-based matching for old absolute-path roi.json files.
        roi = self._persisted_rois.get(video_path)
        if roi is None:
            resolved = str(Path(video_path).resolve())
            for key, r in self._persisted_rois.items():
                if str(Path(key).resolve()) == resolved:
                    roi = r
                    break
        if roi is not None:
            session.set_crop_roi(roi)
        idx = len(self._sessions)
        self._sessions.append(session)
        self.session_added.emit(idx)
        return session

    def remove_session(self, idx: int) -> None:
        """Remove the session at *idx* and adjust active index."""
        if idx < 0 or idx >= len(self._sessions):
            return
        self._sessions.pop(idx)
        self.session_removed.emit(idx)

        if not self._sessions:
            self._active_index = None
            self.active_session_changed.emit(None)
        elif self._active_index is not None:
            if idx == self._active_index:
                # Removed the active session — switch to nearest
                new_idx = min(idx, len(self._sessions) - 1)
                self._active_index = None  # force emit
                self.set_active_session(new_idx)
            elif idx < self._active_index:
                self._active_index -= 1

    def set_active_session(self, idx: int) -> None:
        """Switch the active video session."""
        if idx == self._active_index:
            return
        if idx < 0 or idx >= len(self._sessions):
            return
        self._active_index = idx
        session = self._sessions[idx]
        self.active_session_changed.emit(session)

    # ------------------------------------------------------------------
    # SAM2 predictor
    # ------------------------------------------------------------------

    def set_sam2_predictor(self, pred: SAM2Predictor | None) -> None:
        self._sam2_predictor = pred
        self.sam2_enabled_changed.emit(pred is not None)

    # ------------------------------------------------------------------
    # Viz settings (emit viz_changed)
    # ------------------------------------------------------------------

    def set_show_sam_points(self, v: bool) -> None:
        self.viz.show_sam_points = v
        self.viz_changed.emit()

    def set_show_sam_masks(self, v: bool) -> None:
        self.viz.show_sam_masks = v
        self.viz_changed.emit()

    def set_sam_mask_alpha(self, v: float) -> None:
        self.viz.sam_mask_alpha = v
        self.viz_changed.emit()

    def set_roi_hidden(self, v: bool) -> None:
        self.viz.roi_hidden = v
        self.viz_changed.emit()

    def set_draw_box_mode(self, v: bool) -> None:
        self.viz.sam2_draw_box_mode = v
        self.viz_changed.emit()

    def set_show_annotations(self, v: bool) -> None:
        self.viz.show_annotations = v
        self.viz_changed.emit()

    # ------------------------------------------------------------------
    # ROI persistence
    # ------------------------------------------------------------------

    def save_rois(self) -> None:
        """Persist all session ROIs to roi.json."""
        rois: dict[str, CropROI] = {}
        for s in self._sessions:
            if s.crop_roi is not None:
                rois[s.video_path] = s.crop_roi
        save_roi_json(rois)
        self._persisted_rois = rois

    def collect_rois(self) -> dict[str, CropROI]:
        """Return a dict of video_path -> CropROI for all sessions."""
        return {
            s.video_path: s.crop_roi for s in self._sessions if s.crop_roi is not None
        }

    def collect_annotations(self) -> dict[str, list[Annotation]]:
        """Return a dict of video_path -> annotation list for all sessions."""
        return {
            s.video_path: list(s.annotations) for s in self._sessions if s.annotations
        }

    # ------------------------------------------------------------------
    # Workspace persistence
    # ------------------------------------------------------------------

    def save_workspace(self, path: Path = Path("tt-label-workspace.json")) -> None:
        try:
            data: dict = {
                "version": "2.0",
                "videos": list(dict.fromkeys(s.video_path for s in self._sessions)),
                "active_video_index": self._active_index,
                "selected_frames": {
                    s.video_path: s.selected_frames for s in self._sessions if s.selected_frames
                },
                "sam2_prompts": {},
                "annotations": {
                    s.video_path: [a.model_dump() for a in s.annotations]
                    for s in self._sessions
                    if s.annotations
                },
            }

            # Save only frames that have user prompts (skip propagated-only entries)
            for s in self._sessions:
                if s.sam2_frame_states:
                    prompts: dict = {}
                    for frame_idx, fs in s.sam2_frame_states.items():
                        if not fs.pos_points and not fs.neg_points and fs.box is None:
                            continue
                        prompts[str(frame_idx)] = {
                            "box": fs.box,
                            "pos_points": fs.pos_points,
                            "neg_points": fs.neg_points,
                        }
                    if prompts:
                        data["sam2_prompts"][s.video_path] = prompts

            # Save prediction review state
            predictions: dict = {}
            for s in self._sessions:
                if s.has_predictions and s.review is not None:
                    curation = s.review.curation_map()
                    fp_ids = s.review.false_positive_ids()
                    pred_data: dict = {
                        "dir": str(s.review.predictions_dir),
                        "curation": curation,
                    }
                    if fp_ids:
                        pred_data["false_positives"] = fp_ids
                    predictions[s.video_path] = pred_data
            if predictions:
                data["predictions"] = predictions

            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            print(f"Saved workspace to {path}")

        except Exception as e:
            print(f"Failed to save workspace: {e}")
            traceback.print_exc()

    def load_workspace(
        self,
        path: Path = Path("tt-label-workspace.json"),
        labeled_frames_fn: Callable[[str], set[int]] | None = None,
    ) -> None:
        try:
            if not path.exists():
                return

            data = json.loads(path.read_text(encoding="utf-8"))

            existing_paths = {s.video_path for s in self._sessions}

            # Create sessions for saved videos (deduplicate to handle legacy files)
            seen: set[str] = set()
            for video_path in data.get("videos", []):
                if video_path in seen:
                    continue
                seen.add(video_path)
                # Accept both relative (new) and absolute (old) paths
                p = Path(video_path)
                if p.exists():
                    rel = os.path.relpath(video_path)
                    if rel not in existing_paths:
                        self.add_session(video_path)
                elif p.is_absolute():
                    # Old absolute path no longer valid — skip
                    continue

            # Restore per-session state.
            # Build a lookup from resolved path → session.video_path so we
            # can match old absolute-path keys to new relative sessions.
            saved_selections = data.get(
                "selected_frames", data.get("label_stack", {})
            )
            sam2_prompts = data.get("sam2_prompts", {})
            annotations_data = data.get("annotations", {})

            def _find_vp(stored_key: str) -> str | None:
                """Map a stored (possibly absolute) key to a loaded session's video_path."""
                for s in self._sessions:
                    if s.video_path == stored_key:
                        return s.video_path
                # Resolve-based fallback for old absolute keys
                try:
                    resolved = str(Path(stored_key).resolve())
                    for s in self._sessions:
                        if str(Path(s.video_path).resolve()) == resolved:
                            return s.video_path
                except Exception:
                    pass
                return None

            for s in self._sessions:
                vp = s.video_path

                # Restore selected frames
                sel = saved_selections.get(vp) or saved_selections.get(
                    str(Path(vp).resolve())
                )
                if sel is None:
                    # Try matching any stored key to this session
                    for k, v in saved_selections.items():
                        if _find_vp(k) == vp:
                            sel = v
                            break
                if sel is not None:
                    s.set_selected_frames(sel)

                # Restore SAM2 prompts (masks loaded from dataset on demand)
                prompts = sam2_prompts.get(vp)
                if prompts is None:
                    for k, v in sam2_prompts.items():
                        if _find_vp(k) == vp:
                            prompts = v
                            break
                if prompts is not None:
                    for frame_idx_str, prompt_dict in prompts.items():
                        fi = int(frame_idx_str)
                        fs = SAM2FrameState(
                            box=prompt_dict.get("box"),
                            pos_points=prompt_dict.get("pos_points", []),
                            neg_points=prompt_dict.get("neg_points", []),
                        )
                        s.sam2_frame_states[fi] = fs

                # Restore annotations
                anns = annotations_data.get(vp)
                if anns is None:
                    for k, v in annotations_data.items():
                        if _find_vp(k) == vp:
                            anns = v
                            break
                if anns is not None:
                    s.set_annotations([Annotation(**a) for a in anns])

            # Restore prediction review state
            predictions_data = data.get("predictions", {})
            for s in self._sessions:
                vp = s.video_path
                pred_info = predictions_data.get(vp)
                if pred_info is None:
                    for k, v in predictions_data.items():
                        if _find_vp(k) == vp:
                            pred_info = v
                            break
                if pred_info is not None:
                    pred_dir = Path(pred_info["dir"])
                    if pred_dir.exists() and (pred_dir / "export.json").exists():
                        s.import_predictions(pred_dir)
                        curation_map = pred_info.get("curation", {})
                        fp_ids = pred_info.get("false_positives", [])
                        if (curation_map or fp_ids) and s.review is not None:
                            s.review.restore_curation(curation_map, fp_ids)
                        # Mark labeled frames EDITED *after* restoring saved
                        # curation so new labels override stale PENDING status.
                        if labeled_frames_fn and s.review is not None:
                            s.review.mark_labeled(labeled_frames_fn(vp))
                        # Also mark review frames with SAM2 prompts as EDITED
                        # (prompts mean the user interacted with the frame).
                        if s.review is not None:
                            prompted_fis = {
                                fi for fi, fs in s.sam2_frame_states.items()
                                if fs.pos_points or fs.neg_points or fs.box is not None
                            }
                            if prompted_fis:
                                s.review.mark_labeled(prompted_fis)
                        # Rebuild nav — curation changes may exclude frames
                        # from the filtered view (e.g. "pending" filter).
                        s.rebuild_nav_indices()

            # Restore active session
            active_idx = data.get("active_video_index")
            if active_idx is not None and 0 <= active_idx < len(self._sessions):
                self.set_active_session(active_idx)

        except Exception as e:
            print(f"Failed to load workspace: {e}")
            traceback.print_exc()
