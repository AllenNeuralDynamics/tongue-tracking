from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from .models import CropROI


class VideoManager:
    """Thin wrapper around cv2.VideoCapture with an LRU frame cache."""

    def __init__(self, video_path: str, cache_size: int = 64) -> None:
        self.video_path = video_path
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        self._total_frames: int = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._width: int = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height: int = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._next_frame: int = 0  # frame index that read() would return next

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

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
            if frame_idx != self._next_frame:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = self._cap.read()
            if not ok:
                raise ValueError(
                    f"Could not read frame {frame_idx} from {self.video_path}"
                )
            self._next_frame = frame_idx + 1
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
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self._cap.read()
        if not ok:
            raise ValueError(f"Could not read frame {frame_idx} from {self.video_path}")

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
