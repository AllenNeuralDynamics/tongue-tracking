"""Mask-overlay rendering and ROI geometry helpers.

Pure ``numpy`` + ``cv2`` (no torch/Qt), so this is safe to import anywhere —
``tt-infer``'s overlay-video pipeline uses it, and so does any downstream
visualization such as rendering masks read back from a COCO-RLE Parquet file
(see :mod:`tongue_tracking.mask_rle`).

Coordinate convention: masks are produced/stored at the ROI resolution
(``mask_h`` x ``mask_w`` in the Parquet metadata), *not* at full-frame size.
:func:`place_mask_in_frame` maps an ROI-space mask back onto a full-frame
canvas; :func:`roi_point_to_full` does the same for a single point (centroid,
bbox corner). :func:`render_gray_overlay` is the one-call path: full source
frame in, grayscale-with-pink-overlay full frame out.
"""

from __future__ import annotations

import cv2
import numpy as np

# Translucent overlay colour, BGR — matches tt-infer's overlay video.
OVERLAY_BGR: tuple[int, int, int] = (50, 50, 220)
# Canonical tongue label colour, RGB — matches labelmap.txt / dataset.TONGUE_RGB.
TONGUE_COLOR: tuple[int, int, int] = (250, 50, 83)


def overlay_mask(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    colour: tuple[int, int, int] = OVERLAY_BGR,
    alpha: float = 0.45,
) -> np.ndarray:
    """Composite a translucent *colour* over *image_bgr* where *mask* is set.

    *image_bgr* and *mask* must share ``(H, W)``. Returns a new BGR image;
    pixels outside the mask are left untouched.
    """
    colour_img = np.full_like(image_bgr, colour)
    blended = cv2.addWeighted(image_bgr, 1 - alpha, colour_img, alpha, 0)
    return np.where(mask[:, :, np.newaxis] == 1, blended, image_bgr)


def place_mask_in_frame(
    mask: np.ndarray,
    roi: dict | None,
    frame_h: int,
    frame_w: int,
    interpolation: int = cv2.INTER_NEAREST,
) -> np.ndarray:
    """Resize an ROI-sized *mask* to the ROI box and paste it into a full frame.

    Returns *mask* unchanged when *roi* is ``None``. This is the geometry
    ``tt-infer`` uses to map ROI-space predictions back to full-frame pixels.
    """
    if roi is None:
        return mask
    full = np.zeros((frame_h, frame_w), dtype=mask.dtype)
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    full[y : y + h, x : x + w] = cv2.resize(mask, (w, h), interpolation=interpolation)
    return full


def embed_roi(
    full_frame: np.ndarray,
    roi_overlay: np.ndarray,
    roi: dict,
    box_colour: tuple[int, int, int] = (255, 255, 255),
    box_thickness: int = 1,
) -> np.ndarray:
    """Paste an already-overlaid ROI crop back into *full_frame* and draw its box."""
    out = full_frame.copy()
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    out[y : y + h, x : x + w] = cv2.resize(
        roi_overlay, (w, h), interpolation=cv2.INTER_LINEAR
    )
    cv2.rectangle(out, (x, y), (x + w, y + h), box_colour, box_thickness)
    return out


def mask_to_rgb(
    mask: np.ndarray, colour: tuple[int, int, int] = TONGUE_COLOR
) -> np.ndarray:
    """Convert a binary ``(H, W)`` 0/1 *mask* to an RGB image using *colour*."""
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    rgb[mask > 0] = colour
    return rgb


def roi_point_to_full(
    x: float,
    y: float,
    roi: dict | None,
    mask_w: int | None = None,
    mask_h: int | None = None,
) -> tuple[float, float]:
    """Map an ``(x, y)`` point in ROI/mask space to full-frame pixel coordinates.

    When the stored mask resolution (*mask_w* / *mask_h*) differs from the ROI
    box size, the point is scaled before the ROI offset is added. Pass the
    ``mask_w`` / ``mask_h`` from the Parquet metadata to be safe; when they equal
    the ROI dimensions (the usual case) scaling is a no-op.
    """
    if roi is None:
        return float(x), float(y)
    sx = roi["w"] / mask_w if mask_w else 1.0
    sy = roi["h"] / mask_h if mask_h else 1.0
    return roi["x"] + x * sx, roi["y"] + y * sy


def render_gray_overlay(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    roi: dict | None,
    colour: tuple[int, int, int] = OVERLAY_BGR,
    alpha: float = 0.45,
    draw_box: bool = True,
) -> np.ndarray:
    """Render *frame_bgr* as grayscale with an ROI-space *mask* overlaid.

    *frame_bgr* is the full source frame; *mask* is the ROI-resolution binary
    (0/1) mask as stored in the Parquet file. The frame is desaturated to gray,
    the mask is placed at its ROI location, the translucent overlay is
    composited, and (optionally) the ROI box is drawn. Returns a full-frame BGR
    image ready for ``cv2.imwrite`` / a ``VideoWriter``.
    """
    frame_h, frame_w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    full_mask = place_mask_in_frame(mask, roi, frame_h, frame_w)
    out = overlay_mask(base, full_mask, colour=colour, alpha=alpha)
    if draw_box and roi is not None:
        x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1)
    return out
