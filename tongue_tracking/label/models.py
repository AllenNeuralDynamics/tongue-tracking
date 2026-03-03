"""Simplified data models - SAM2 workflow only."""

from __future__ import annotations

from enum import Enum

from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict


class CurationStatus(str, Enum):
    """Status of a prediction during review."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EDITED = "edited"


class CropROI(BaseModel):
    """Crop region for visualization only (does not affect export coordinates)."""

    x: int
    y: int
    w: int
    h: int


class SAM2FrameState(BaseModel):
    """SAM2 prompts and mask for a specific frame."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    box: list[float] | None = None  # [x0, y0, x1, y1] in full frame coordinates
    pos_points: list[tuple[float, float]] = []  # Positive points
    neg_points: list[tuple[float, float]] = []  # Negative points
    current_mask: NDArray | None = None  # Current mask (numpy array)

    @property
    def has_user_prompts(self) -> bool:
        """True if the user has placed any interactive prompts on this frame."""
        return bool(self.pos_points) or bool(self.neg_points) or self.box is not None


class Annotation(BaseModel):
    """A user-placed annotation (point or polygon) with a label.

    Coordinates are stored in full-frame pixels (independent of any crop ROI).
    ``kind`` is either ``"point"`` (single vertex) or ``"polygon"`` (ordered list of vertices).
    ``data`` is a list of ``[x, y]`` pairs.
    """

    label: str
    kind: str  # "point" or "polygon"
    data: list[list[float]]  # [[x, y], ...]  full-frame coordinates
