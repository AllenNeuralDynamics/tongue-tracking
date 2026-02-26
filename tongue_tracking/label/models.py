"""Simplified data models - SAM2 workflow only."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class CropROI(BaseModel):
    """Crop region for visualization only (does not affect export coordinates)."""

    x: int
    y: int
    w: int
    h: int


class VideoSettings(BaseModel):
    """Minimal video configuration."""

    video_path: str


class SAM2FrameState(BaseModel):
    """SAM2 prompts and mask for a specific frame."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    box: list[float] | None = None  # [x0, y0, x1, y1] in full frame coordinates
    pos_points: list[tuple[float, float]] = []  # Positive points
    neg_points: list[tuple[float, float]] = []  # Negative points
    current_mask: object | None = None  # Current mask (numpy array)


class Annotation(BaseModel):
    """A user-placed annotation (point or polygon) with a label.

    Coordinates are stored in full-frame pixels (independent of any crop ROI).
    ``kind`` is either ``"point"`` (single vertex) or ``"polygon"`` (ordered list of vertices).
    ``data`` is a list of ``[x, y]`` pairs.
    """

    label: str
    kind: str  # "point" or "polygon"
    data: list[list[float]]  # [[x, y], ...]  full-frame coordinates


class AppState(BaseModel):
    """Simplified application state - SAM2 only."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    open_videos: list[VideoSettings] = []
    active_video_index: int | None = None
    subsampled_indices: list[int] = []
    current_frame_pos: int = 0
    label_stack: dict[
        str, list[int]
    ] = {}  # video_path → frame indices marked for export
    crop_rois: dict[str, CropROI] = {}  # video_path → crop ROI (visualization only)
    annotations: dict[str, list[Annotation]] = {}  # video_path → list of annotations

    # SAM2 state
    sam2_frame_states: dict[
        str, dict[int, SAM2FrameState]
    ] = {}  # video_path → frame_idx → state
    sam2_predictor: object | None = None
    sam2_draw_box_mode: bool = False  # Whether we're in box drawing mode

    # Visualization controls
    show_sam_points: bool = True
    show_sam_masks: bool = True
    sam_mask_alpha: float = 0.4
