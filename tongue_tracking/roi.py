"""Shared ROI crop helper.

Used by ``label/dataset.py`` (save-time crop), ``extract.py`` (frame
extraction), and ``infer.py`` (runtime crop for inference).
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
