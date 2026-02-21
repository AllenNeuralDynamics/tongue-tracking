"""Pure SVG builder for annotation overlay.

No NiceGUI imports — keeps this module easily testable.
"""
from __future__ import annotations

from .models import (
    AppState,
    COCOMaskAnnotation,
    COCOPointAnnotation,
    COCORectAnnotation,
    FrameAnnotations,
)

# 8-color palette cycling by category_id
_PALETTE = [
    "#e6194b",  # red
    "#3cb44b",  # green
    "#4363d8",  # blue
    "#f58231",  # orange
    "#911eb4",  # purple
    "#42d4f4",  # cyan
    "#f032e6",  # magenta
    "#bfef45",  # lime
]


def _category_color(category_id: int) -> str:
    return _PALETTE[(category_id - 1) % len(_PALETTE)]


def _pts_str(vertices: list[tuple[float, float]]) -> str:
    return " ".join(f"{x},{y}" for x, y in vertices)


def build_svg(state: AppState, img_w: int, img_h: int) -> str:
    """Return an SVG string overlaying annotations on an image of size img_w × img_h."""
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{img_w}" height="{img_h}" '
        f'style="position:absolute;top:0;left:0;overflow:visible">'
    ]

    # Current frame annotations
    video = state.open_videos[state.active_video_index] if state.active_video_index is not None else None
    fa: FrameAnnotations | None = None
    if video is not None:
        frame_idx = (
            state.subsampled_indices[state.current_frame_pos]
            if state.current_frame_pos < len(state.subsampled_indices)
            else -1
        )
        fa = state.annotations.get(video.video_path, {}).get(frame_idx)

    if fa is not None:
        # --- Masks ---
        for ann in fa.masks:
            color = _category_color(ann.category_id)
            selected = ann.id == state.selected_annotation_id
            stroke_w = "3" if selected else "1.5"
            stroke = "yellow" if selected else color
            for seg in ann.segmentation:
                pts = [(seg[i], seg[i + 1]) for i in range(0, len(seg) - 1, 2)]
                if not pts:
                    continue
                parts.append(
                    f'<polygon data-id="{ann.id}" points="{_pts_str(pts)}" '
                    f'fill="{color}" fill-opacity="0.25" '
                    f'stroke="{stroke}" stroke-width="{stroke_w}"/>'
                )
                if selected:
                    for px, py in pts:
                        parts.append(
                            f'<circle cx="{px}" cy="{py}" r="4" '
                            f'fill="yellow" stroke="black" stroke-width="1"/>'
                        )

        # --- Rects ---
        for ann in fa.rects:
            color = _category_color(ann.category_id)
            selected = ann.id == state.selected_annotation_id
            stroke_w = "3" if selected else "1.5"
            stroke = "yellow" if selected else color
            bx, by, bw, bh = ann.bbox
            parts.append(
                f'<rect data-id="{ann.id}" x="{bx}" y="{by}" width="{bw}" height="{bh}" '
                f'fill="{color}" fill-opacity="0.15" '
                f'stroke="{stroke}" stroke-width="{stroke_w}"/>'
            )

        # --- Points ---
        for ann in fa.points:
            color = _category_color(ann.category_id)
            selected = ann.id == state.selected_annotation_id
            r = "7" if selected else "5"
            stroke = "yellow" if selected else "white"
            px, py = ann.keypoints[0], ann.keypoints[1]
            parts.append(
                f'<circle data-id="{ann.id}" cx="{px}" cy="{py}" r="{r}" '
                f'fill="{color}" stroke="{stroke}" stroke-width="1.5"/>'
            )

    # --- WIP: polygon ---
    if state.polygon_wip is not None:
        wip = state.polygon_wip
        color = _category_color(wip.category_id)
        verts = wip.vertices
        mx, my = state.mouse_pos

        if len(verts) >= 1:
            # Dashed polyline from first vertex through all vertices to cursor
            all_pts = list(verts) + [(mx, my)]
            parts.append(
                f'<polyline points="{_pts_str(all_pts)}" '
                f'fill="none" stroke="{color}" stroke-width="1.5" '
                f'stroke-dasharray="5,3"/>'
            )
            # Vertex dots
            for px, py in verts:
                parts.append(
                    f'<circle cx="{px}" cy="{py}" r="3" '
                    f'fill="{color}" stroke="white" stroke-width="1"/>'
                )
            # Snap circle on first vertex if ≥3 points
            if len(verts) >= 3:
                fx, fy = verts[0]
                parts.append(
                    f'<circle cx="{fx}" cy="{fy}" r="10" '
                    f'fill="none" stroke="{color}" stroke-width="1.5" '
                    f'stroke-dasharray="3,2" opacity="0.7"/>'
                )

    # --- WIP: rect ---
    if state.rect_wip is not None:
        wip = state.rect_wip
        color = _category_color(wip.category_id)
        x = min(wip.x0, wip.x1)
        y = min(wip.y0, wip.y1)
        w = abs(wip.x1 - wip.x0)
        h = abs(wip.y1 - wip.y0)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            f'fill="{color}" fill-opacity="0.15" '
            f'stroke="{color}" stroke-width="1.5" stroke-dasharray="5,3"/>'
        )
    
    # --- SAM2 prompts ---
    if state.sam2_mode:
        # Draw bounding box
        if state.sam2_box is not None:
            x0, y0, x1, y1 = state.sam2_box
            x = min(x0, x1)
            y = min(y0, y1)
            w = abs(x1 - x0)
            h = abs(y1 - y0)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                f'fill="none" stroke="#00FFFF" stroke-width="2" '
                f'stroke-dasharray="5,3"/>'
            )
        
        # Draw positive points (green)
        for px, py in state.sam2_pos_points:
            parts.append(
                f'<circle cx="{px}" cy="{py}" r="6" '
                f'fill="#00FF00" stroke="white" stroke-width="2"/>'
            )
        
        # Draw negative points (red)
        for nx, ny in state.sam2_neg_points:
            parts.append(
                f'<circle cx="{nx}" cy="{ny}" r="6" '
                f'fill="#FF0000" stroke="white" stroke-width="2"/>'
            )
        
        # Draw SAM2 mask overlay if available
        if state.sam2_current_mask is not None:
            import numpy as np
            import cv2
            mask = state.sam2_current_mask
            if isinstance(mask, np.ndarray) and mask.size > 0:
                # Ensure mask is 2D single-channel uint8
                if mask.ndim > 2:
                    # If mask has extra dimensions, squeeze and take first channel
                    mask = mask.squeeze()
                    if mask.ndim > 2:
                        # Still has multiple channels, take first one
                        mask = mask[:, :, 0] if mask.shape[2] <= mask.shape[0] else mask[0]
                if mask.ndim == 2:
                    # Convert to contiguous uint8 array for OpenCV
                    mask_uint8 = np.ascontiguousarray(mask, dtype=np.uint8)
                    # Find contours of the mask
                    contours, _ = cv2.findContours(
                        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    # Draw each contour as a polygon
                    for contour in contours:
                        if len(contour) >= 3:  # Need at least 3 points
                            pts = [(int(pt[0][0]), int(pt[0][1]))
                                   for pt in contour]
                            parts.append(
                                f'<polygon points="{_pts_str(pts)}" '
                                f'fill="#FF00FF" fill-opacity="0.3" '
                                f'stroke="#FF00FF" stroke-width="2"/>'
                            )
    
    # --- SAM3 prompts ---
    if state.sam3_mode:
        # Draw bounding box (orange color to distinguish from SAM2)
        if state.sam3_box is not None:
            x0, y0, x1, y1 = state.sam3_box
            x = min(x0, x1)
            y = min(y0, y1)
            w = abs(x1 - x0)
            h = abs(y1 - y0)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                f'fill="none" stroke="#FFA500" stroke-width="2" '
                f'stroke-dasharray="5,3"/>'
            )
            
            # Add text label with prompt near box
            if state.sam3_text_prompt and state.sam3_text_prompt.strip():
                # Truncate long text
                text = state.sam3_text_prompt[:40] + "..." if len(state.sam3_text_prompt) > 40 else state.sam3_text_prompt
                label_x = x
                label_y = y - 5
                parts.append(
                    f'<text x="{label_x}" y="{label_y}" '
                    f'fill="#FFA500" font-size="14" font-weight="bold" '
                    f'stroke="black" stroke-width="0.5">{text}</text>'
                )
        
        # Draw positive points (green)
        for px, py in state.sam3_pos_points:
            parts.append(
                f'<circle cx="{px}" cy="{py}" r="4" '
                f'fill="#00FF00" stroke="black" stroke-width="1.5"/>'
            )
        
        # Draw negative points (red)
        for px, py in state.sam3_neg_points:
            parts.append(
                f'<circle cx="{px}" cy="{py}" r="4" '
                f'fill="#FF0000" stroke="black" stroke-width="1.5"/>'
            )
        
        # Draw SAM3 mask overlay if available (blue-green tint)
        if state.sam3_current_mask is not None:
            import numpy as np
            import cv2
            mask = state.sam3_current_mask
            if isinstance(mask, np.ndarray) and mask.size > 0:
                # Ensure mask is 2D single-channel uint8
                if mask.ndim > 2:
                    mask = mask.squeeze()
                    if mask.ndim > 2:
                        mask = mask[:, :, 0] if mask.shape[2] <= mask.shape[0] else mask[0]
                if mask.ndim == 2:
                    # Convert to contiguous uint8 array for OpenCV
                    mask_uint8 = np.ascontiguousarray(mask, dtype=np.uint8)
                    # Find contours of the mask
                    contours, _ = cv2.findContours(
                        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    # Draw each contour as a polygon (cyan/blue color)
                    for contour in contours:
                        if len(contour) >= 3:  # Need at least 3 points
                            pts = [(int(pt[0][0]), int(pt[0][1]))
                                   for pt in contour]
                            parts.append(
                                f'<polygon points="{_pts_str(pts)}" '
                                f'fill="#00CED1" fill-opacity="0.4" '
                                f'stroke="#00CED1" stroke-width="2"/>'
                            )

    parts.append("</svg>")
    return "\n".join(parts)
