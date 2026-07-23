"""Frame-exact seeking for this project's non-uniform-timeline MP4s.

cv2's ``CAP_PROP_POS_FRAMES`` maps a frame *number* to a time using an assumed
constant frame rate. On these videos the container timeline is non-uniform (a
nominal-1000 / actual-~500 fps "seam-glitch" grid), so that mapping is wrong and
the seek silently lands 1-2 frames off — enough to misalign a mask from its
image. We instead read each frame's true presentation PTS from the MP4 ``moov``
once (``aind_video_utils.read_mp4_frame_index``) and seek by
``CAP_PROP_POS_MSEC``, which is frame-exact.

"Frame N" throughout means the Nth frame in *presentation* order — the same
numbering a sequential ``cap.read()`` loop produces, and therefore the numbering
``tt-infer`` writes as ``frame_index``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def build_frame_index(video_path: str | Path):
    """Parse the MP4 ``moov`` sample tables for frame-exact seeking.

    Returns an ``aind_video_utils.Mp4FrameIndex``, or ``None`` when the file has
    no usable index (non-MP4, missing ``moov``, or an edit list that is not
    frame-addressing-safe) — callers then fall back to frame-number seeking.
    Cheap enough to call once per open (~0.3 s on a 2.5M-frame file); reuse the
    result rather than rebuilding per seek.
    """
    try:
        from aind_video_utils import read_mp4_frame_index

        index = read_mp4_frame_index(str(video_path))
    except Exception as e:  # noqa: BLE001 - any parse failure → cv2 fallback
        logger.warning(
            "No usable MP4 frame index for %s (%s); falling back to frame-index "
            "seeking, which may be inaccurate on non-uniform timelines.",
            video_path,
            e,
        )
        return None
    if not index.is_frame_addressing_safe():
        logger.warning(
            "%s has an edit list that is not frame-addressing-safe; falling back "
            "to frame-index seeking.",
            video_path,
        )
        return None
    return index


def seek_to_frame(cap: cv2.VideoCapture, frame_idx: int, index) -> None:
    """Position *cap* so the next ``read()`` returns presentation-order *frame_idx*.

    Seeks by true presentation time when *index* is available (frame-exact), else
    by frame number (cv2's inaccurate default). Pass ``index=None`` to force the
    fallback.
    """
    if index is not None:
        try:
            seconds = index.presentation_seconds(frame_idx)
        except ValueError:
            pass  # out of range / non-monotonic PTS → frame-index seek
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
            return
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
