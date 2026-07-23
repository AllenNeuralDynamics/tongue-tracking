from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from ..video_seek import build_frame_index, seek_to_frame
from .models import CropROI


class VideoManager:
    """Thin wrapper around cv2.VideoCapture with an LRU frame cache.

    Random access seeks by *presentation time*, not frame index: cv2's
    ``CAP_PROP_POS_FRAMES`` maps a frame number to a time using an assumed
    constant frame rate, which is wrong on the non-uniform ("seam-glitch")
    timelines of this project's videos and silently lands 1-2 frames off. We
    instead read the true per-frame presentation PTS from the MP4 ``moov``
    (``aind_video_utils.read_mp4_frame_index``, parsed once at construction)
    and seek via ``CAP_PROP_POS_MSEC``, which is frame-exact. Frame *N* here is
    the Nth frame in presentation order — the same numbering ``tt-infer`` uses,
    so masks indexed by ``frame_index`` align with the image shown.

    Falls back to ``CAP_PROP_POS_FRAMES`` when the file has no usable frame
    index (non-MP4, missing ``moov``, or an edit list that isn't
    frame-addressing-safe).
    """

    def __init__(self, video_path: str, cache_size: int = 64) -> None:
        self.video_path = video_path
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        self._width: int = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height: int = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._next_frame: int = 0  # frame index that read() would return next

        # Parse the moov sample tables once for frame-exact time seeking. n_samples
        # is also more reliable than CAP_PROP_FRAME_COUNT on these files.
        self._index = build_frame_index(video_path)
        if self._index is not None:
            self._total_frames: int = self._index.n_samples
        else:
            self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def _decode_at(self, frame_idx: int) -> np.ndarray:
        """Seek (only if not already positioned there) and read *frame_idx* as BGR."""
        if frame_idx != self._next_frame:
            seek_to_frame(self._cap, frame_idx, self._index)
        ok, frame = self._cap.read()
        if not ok:
            raise ValueError(f"Could not read frame {frame_idx} from {self.video_path}")
        self._next_frame = frame_idx + 1
        return frame

    def get_frame(
        self,
        frame_idx: int,
        crop_roi: CropROI | None = None,
    ) -> np.ndarray:
        """Decode frame_idx from the video and return BGR numpy array.

        Decoded frames are cached (LRU) so repeated access is free.
        """
        if frame_idx in self._cache:
            self._cache.move_to_end(frame_idx)
            frame = self._cache[frame_idx]
        else:
            frame = self._decode_at(frame_idx)
            self._cache[frame_idx] = frame
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

        if crop_roi is not None:
            x, y, w, h = crop_roi.x, crop_roi.y, crop_roi.w, crop_roi.h
            frame = frame[y : y + h, x : x + w]

        return frame

    def get_frame_jpeg(
        self,
        frame_idx: int,
        crop_roi: CropROI | None = None,
        jpeg_quality: int = 90,
    ) -> bytes:
        """Decode *frame_idx* from the video and return JPEG bytes."""
        frame = self._decode_at(frame_idx)

        if crop_roi is not None:
            x, y, w, h = crop_roi.x, crop_roi.y, crop_roi.w, crop_roi.h
            frame = frame[y : y + h, x : x + w]

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return bytes(buf)

    def get_frame_shape(self, crop_roi: CropROI | None = None) -> tuple[int, int]:
        """Return (width, height) after optional crop."""
        if crop_roi is None:
            return self._width, self._height
        return crop_roi.w, crop_roi.h

    def release(self) -> None:
        self._cap.release()

    def __del__(self) -> None:
        try:
            self._cap.release()
        except Exception:
            pass
