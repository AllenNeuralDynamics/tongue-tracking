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

    parts.append("</svg>")
    return "\n".join(parts)
