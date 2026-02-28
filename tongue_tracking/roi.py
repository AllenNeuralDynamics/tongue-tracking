"""Shared ROI crop and orientation helpers.

Used by ``label/dataset.py`` (save-time crop), ``extract.py`` (frame
extraction), and ``infer.py`` (runtime crop + rotate for inference).
"""

from __future__ import annotations

import numpy as np


def crop_to_roi(array: np.ndarray, roi: dict) -> np.ndarray:
    """Crop a HxW or HxWxC array to ROI bounds.

    *roi* must have keys ``x``, ``y``, ``w``, ``h`` -- works with both
    plain dicts and pydantic ``.model_dump()`` output.
    """
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    return array[y : y + h, x : x + w]


def ensure_landscape(array: np.ndarray) -> np.ndarray:
    """Rotate a portrait (H > W) array 90 deg CCW to landscape.

    No-op if already landscape.  Returns a contiguous copy when rotated.
    """
    if array.shape[0] > array.shape[1]:
        return np.rot90(array, k=1).copy()
    return array



def undo_landscape(array: np.ndarray, was_portrait: bool) -> np.ndarray:
    """Reverse the :func:`ensure_landscape` rotation (CW 90 deg).

    No-op if *was_portrait* is False.  Returns a contiguous copy when rotated.
    """
    if was_portrait:
        return np.rot90(array, k=-1).copy()
    return array
