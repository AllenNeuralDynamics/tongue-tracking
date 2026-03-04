"""Shared frame-ID generation.

Used by ``label/dataset.py`` (labeling UI) and ``infer.py`` (dataset export)
to produce collision-safe identifiers without either module importing the other.
"""

from __future__ import annotations

import hashlib


def make_frame_id(frame_idx: int, video_path: str) -> str:
    """Return a collision-safe frame ID: ``{idx:06d}_{sha256(video_path)[:8].hex()}``."""
    digest = hashlib.sha256(video_path.encode()).digest()[:8].hex()
    return f"{frame_idx:06d}_{digest}"
