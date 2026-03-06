"""Pure QA statistics for binary segmentation masks.

No file I/O, no Qt, no torch — just numpy + cv2.
Reusable from both ``tt-infer`` (dataset export) and ``tt-qa`` (standalone QA).
"""

from __future__ import annotations

import cv2
import numpy as np

# Default thresholds for flagging suspect predictions.
DEFAULT_THRESHOLDS = {
    "area_delta": 0.5,
    "centroid_delta": 30.0,
    "confidence_mean": 0.5,
    "gt_iou": 0.7,
    "circularity": 0.3,
}

# Window size for rolling centroid jitter computation.
_JITTER_WINDOW = 5


def frame_stats(
    mask: np.ndarray,
    confidence: np.ndarray | None = None,
) -> dict:
    """Compute per-frame statistics from a binary mask.

    Parameters
    ----------
    mask : (H, W) uint8 array with values 0/1.
    confidence : optional (H, W) float32 confidence map (0.0–1.0).

    Returns
    -------
    dict with keys: area, num_components, bbox, centroid, confidence_mean,
    circularity, perimeter.
    """
    area = int(mask.sum())

    stats: dict = {
        "area": area,
        "num_components": 0,
        "bbox": [0, 0, 0, 0],
        "centroid": [0.0, 0.0],
        "confidence_mean": 0.0,
        "circularity": 0.0,
        "perimeter": 0.0,
    }

    if area == 0:
        return stats

    num_labels, _labels, cc_stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    # label 0 is background
    stats["num_components"] = num_labels - 1

    # Bounding box and centroid of the largest foreground component
    if num_labels > 1:
        # Find largest foreground component (skip label 0 = background)
        fg_areas = cc_stats[1:, cv2.CC_STAT_AREA]
        largest = int(fg_areas.argmax()) + 1
        stats["bbox"] = [
            int(cc_stats[largest, cv2.CC_STAT_LEFT]),
            int(cc_stats[largest, cv2.CC_STAT_TOP]),
            int(cc_stats[largest, cv2.CC_STAT_WIDTH]),
            int(cc_stats[largest, cv2.CC_STAT_HEIGHT]),
        ]
        stats["centroid"] = [
            float(centroids[largest, 0]),
            float(centroids[largest, 1]),
        ]

    # Contour circularity: 4π·area / perimeter².  1.0 = perfect circle.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(largest_contour, closed=True)
        stats["perimeter"] = round(float(perimeter), 2)
        if perimeter > 0:
            stats["circularity"] = round(
                float(4 * np.pi * cv2.contourArea(largest_contour) / (perimeter**2)),
                4,
            )

    if confidence is not None and area > 0:
        stats["confidence_mean"] = float(confidence[mask > 0].mean())

    return stats


def temporal_stats(
    stats_list: list[dict],
    masks: list[np.ndarray] | None = None,
) -> list[dict]:
    """Add temporal metrics to each frame's stats.

    Metrics added:
    - ``area_delta``: relative area change from previous frame.
    - ``centroid_delta``: pixel distance from previous centroid.
    - ``centroid_jitter``: rolling std-dev of centroid over a window
      (high = noisy predictions, low = smooth tracking).
    - ``boundary_iou``: IoU of a dilated contour band between consecutive
      frames (requires *masks*).  Measures boundary stability independent
      of overall mask overlap.

    Parameters
    ----------
    stats_list : per-frame stats dicts (modified in-place).
    masks : optional list of (H, W) uint8 masks, same length as stats_list.
            Required for boundary_iou computation.

    Operates in-place and returns the same list for chaining convenience.
    """
    w = _JITTER_WINDOW

    for i, s in enumerate(stats_list):
        if i == 0 or s["area"] == 0 or stats_list[i - 1]["area"] == 0:
            s["area_delta"] = 0.0
            s["centroid_delta"] = 0.0
        else:
            prev = stats_list[i - 1]
            prev_area = prev["area"]
            s["area_delta"] = abs(s["area"] - prev_area) / max(prev_area, 1)
            cx, cy = s["centroid"]
            px, py = prev["centroid"]
            s["centroid_delta"] = float(np.hypot(cx - px, cy - py))

        # Rolling centroid jitter: std-dev of centroid positions in window
        window_start = max(0, i - w + 1)
        centroids_in_window = [
            stats_list[j]["centroid"]
            for j in range(window_start, i + 1)
            if stats_list[j]["area"] > 0
        ]
        if len(centroids_in_window) >= 2:
            pts = np.array(centroids_in_window)
            s["centroid_jitter"] = round(float(pts.std(axis=0).mean()), 2)
        else:
            s["centroid_jitter"] = 0.0

        # Boundary IoU between consecutive masks
        if (
            masks is not None
            and i > 0
            and s["area"] > 0
            and stats_list[i - 1]["area"] > 0
        ):
            s["boundary_iou"] = round(_boundary_iou(masks[i - 1], masks[i]), 4)
        else:
            s.setdefault("boundary_iou", 0.0)

    return stats_list


def _boundary_iou(
    mask_a: np.ndarray, mask_b: np.ndarray, dilation_px: int = 3
) -> float:
    """IoU of dilated boundary bands between two masks."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)
    )
    border_a = cv2.dilate(mask_a, kernel) - cv2.erode(mask_a, kernel)
    border_b = cv2.dilate(mask_b, kernel) - cv2.erode(mask_b, kernel)
    intersection = int(np.logical_and(border_a, border_b).sum())
    union = int(np.logical_or(border_a, border_b).sum())
    return intersection / union if union > 0 else 0.0


def flag_frames(
    stats_list: list[dict],
    thresholds: dict | None = None,
) -> list[dict]:
    """Add a ``flags`` list to each frame's stats.

    Flags: ``multi_component``, ``isolated_zero``, ``area_jump``,
    ``centroid_jump``, ``low_confidence``, ``low_iou``, ``jagged_boundary``.

    Operates in-place and returns the same list for chaining convenience.
    """
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    for i, s in enumerate(stats_list):
        flags: list[str] = []

        if s["num_components"] > 1:
            flags.append("multi_component")

        # Isolated zero: area == 0 but both neighbours have area > 0
        if s["area"] == 0:
            prev_ok = i > 0 and stats_list[i - 1]["area"] > 0
            next_ok = i < len(stats_list) - 1 and stats_list[i + 1]["area"] > 0
            if prev_ok and next_ok:
                flags.append("isolated_zero")

        if s.get("area_delta", 0.0) > th["area_delta"]:
            flags.append("area_jump")

        if s.get("centroid_delta", 0.0) > th["centroid_delta"]:
            flags.append("centroid_jump")

        if 0 < s.get("confidence_mean", 1.0) < th["confidence_mean"]:
            flags.append("low_confidence")

        gt_iou = s.get("gt_iou")
        if gt_iou is not None and gt_iou < th["gt_iou"]:
            flags.append("low_iou")

        circ = s.get("circularity", 1.0)
        if 0 < circ < th["circularity"]:
            flags.append("jagged_boundary")

        s["flags"] = flags
    return stats_list


def compute_qa(
    masks_and_conf: list[tuple[np.ndarray, np.ndarray | None]],
    **thresholds: float,
) -> list[dict]:
    """Convenience wrapper: frame_stats → temporal_stats → flag_frames."""
    masks = [m for m, _ in masks_and_conf]
    stats_list = [frame_stats(m, c) for m, c in masks_and_conf]
    temporal_stats(stats_list, masks=masks)
    flag_frames(stats_list, thresholds if thresholds else None)
    return stats_list


def qa_summary(
    stats_list: list[dict],
    frame_ids: list[str],
    thresholds: dict | None = None,
) -> dict:
    """Build a top-level QA summary dict for export.json."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    flagged = [fid for fid, s in zip(frame_ids, stats_list) if s.get("flags")]
    return {
        "thresholds": th,
        "flagged_frames": flagged,
        "total_frames": len(stats_list),
        "flagged_count": len(flagged),
    }
