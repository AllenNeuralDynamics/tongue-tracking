"""AnnotationCanvas — PySide6 QGraphicsScene-based annotation overlay.

Replaces the old build_svg() SVG-string approach.
Call sequence each frame:
  canvas.set_frame(bgr)          # display a BGR numpy frame
  canvas.refresh_annotations(state, img_w, img_h)  # rebuild overlays
"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QPointF
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPen,
    QPixmap,
    QPolygonF,
    QImage,
)
from PySide6.QtWidgets import QGraphicsScene, QGraphicsPixmapItem

from .models import AppState, FrameAnnotations

# ── Palette (same as old canvas.py) ────────────────────────────────────────────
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

# Z-layer constants
_Z_FRAME = 0.0
_Z_ANNS = 1.0
_Z_MASK_OVERLAY = 1.5
_Z_WIP = 2.0
_Z_PROMPTS = 2.5


def _cat_color(category_id: int, alpha: int = 255) -> QColor:
    c = QColor(_PALETTE[(category_id - 1) % len(_PALETTE)])
    c.setAlpha(alpha)
    return c


def _make_pen(color: QColor, width: float = 1.5, dashed: bool = False) -> QPen:
    pen = QPen(color, width)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    return pen


def _bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    """Convert a BGR numpy array to QPixmap."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    img = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img.copy())  # .copy() detaches from numpy memory


class AnnotationCanvas(QGraphicsScene):
    """Live QGraphicsScene carrying a video frame + annotation overlays."""

    def __init__(self) -> None:
        super().__init__()
        self._frame_item: QGraphicsPixmapItem | None = None
        self._overlay_items: list = []

    # ── Public API ─────────────────────────────────────────────────────────────

    def set_frame(self, bgr: np.ndarray) -> None:
        """Display a BGR numpy frame as the background."""
        px = _bgr_to_pixmap(bgr)
        if self._frame_item is None:
            self._frame_item = QGraphicsPixmapItem(px)
            self._frame_item.setZValue(_Z_FRAME)
            self.addItem(self._frame_item)
        else:
            self._frame_item.setPixmap(px)
        self.setSceneRect(self._frame_item.boundingRect())

    def clear_frame(self) -> None:
        """Remove all items including the frame."""
        self.clear()
        self._frame_item = None
        self._overlay_items = []

    def refresh_annotations(
        self, 
        state: AppState, 
        img_w: int, 
        img_h: int,
        sam2_frame_state = None,  # Optional SAM2FrameState
        sam3_frame_state = None,  # Optional SAM3FrameState
    ) -> None:
        """Rebuild all overlay items from AppState (frame image unchanged)."""
        self._clear_overlays()

        video = (
            state.open_videos[state.active_video_index]
            if state.active_video_index is not None
            else None
        )
        fa: FrameAnnotations | None = None
        if video is not None:
            frame_idx = (
                state.subsampled_indices[state.current_frame_pos]
                if state.current_frame_pos < len(state.subsampled_indices)
                else -1
            )
            fa = state.annotations.get(video.video_path, {}).get(frame_idx)

        if fa is not None:
            self._draw_saved_annotations(fa, state.selected_annotation_id)

        if state.polygon_wip is not None:
            self._draw_polygon_wip(state)

        if state.rect_wip is not None:
            self._draw_rect_wip(state.rect_wip)

        if state.sam2_mode and sam2_frame_state is not None:
            self._draw_sam2_overlays(state, sam2_frame_state)

        if state.sam3_mode and sam3_frame_state is not None:
            self._draw_sam3_overlays(state, sam3_frame_state)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _clear_overlays(self) -> None:
        for item in self._overlay_items:
            self.removeItem(item)
        self._overlay_items = []

    def _add(self, item, z: float) -> None:
        item.setZValue(z)
        self.addItem(item)
        self._overlay_items.append(item)

    def _draw_saved_annotations(
        self, fa: FrameAnnotations, selected_id: int | None
    ) -> None:
        # Masks (polygons)
        for ann in fa.masks:
            color = _cat_color(ann.category_id)
            selected = ann.id == selected_id
            stroke = QColor("yellow") if selected else color
            pen = _make_pen(stroke, 3.0 if selected else 1.5)
            fill = _cat_color(ann.category_id, 64)
            for seg in ann.segmentation:
                pts = [
                    QPointF(seg[i], seg[i + 1])
                    for i in range(0, len(seg) - 1, 2)
                ]
                if not pts:
                    continue
                poly = QPolygonF(pts)
                item = self.addPolygon(poly, pen, QBrush(fill))
                item.setZValue(_Z_ANNS)
                item.setData(0, ann.id)
                self._overlay_items.append(item)
                if selected:
                    for pt in pts:
                        c = self.addEllipse(
                            pt.x() - 4, pt.y() - 4, 8, 8,
                            QPen(QColor("black"), 1),
                            QBrush(QColor("yellow")),
                        )
                        c.setZValue(_Z_ANNS + 0.1)
                        self._overlay_items.append(c)

        # Rects
        for ann in fa.rects:
            color = _cat_color(ann.category_id)
            selected = ann.id == selected_id
            stroke = QColor("yellow") if selected else color
            pen = _make_pen(stroke, 3.0 if selected else 1.5)
            fill = _cat_color(ann.category_id, 38)
            bx, by, bw, bh = ann.bbox
            item = self.addRect(QRectF(bx, by, bw, bh), pen, QBrush(fill))
            item.setZValue(_Z_ANNS)
            item.setData(0, ann.id)
            self._overlay_items.append(item)

        # Points
        for ann in fa.points:
            color = _cat_color(ann.category_id)
            selected = ann.id == selected_id
            r = 7.0 if selected else 5.0
            stroke = QColor("yellow") if selected else QColor("white")
            pen = _make_pen(stroke, 1.5)
            px, py = ann.keypoints[0], ann.keypoints[1]
            item = self.addEllipse(
                px - r, py - r, r * 2, r * 2, pen, QBrush(color)
            )
            item.setZValue(_Z_ANNS)
            item.setData(0, ann.id)
            self._overlay_items.append(item)

    def _draw_polygon_wip(self, state: AppState) -> None:
        wip = state.polygon_wip
        color = _cat_color(wip.category_id)
        verts = wip.vertices
        mx, my = state.mouse_pos
        if not verts:
            return
        all_pts = list(verts) + [(mx, my)]
        pen = _make_pen(color, 1.5, dashed=True)
        # Draw polyline segments
        for i in range(len(all_pts) - 1):
            x0, y0 = all_pts[i]
            x1, y1 = all_pts[i + 1]
            line = self.addLine(x0, y0, x1, y1, pen)
            line.setZValue(_Z_WIP)
            self._overlay_items.append(line)
        # Vertex dots
        for vx, vy in verts:
            dot = self.addEllipse(
                vx - 3, vy - 3, 6, 6,
                _make_pen(QColor("white"), 1),
                QBrush(color),
            )
            dot.setZValue(_Z_WIP + 0.1)
            self._overlay_items.append(dot)
        # Snap circle on first vertex when ≥3 points
        if len(verts) >= 3:
            fx, fy = verts[0]
            snap = self.addEllipse(
                fx - 10, fy - 10, 20, 20,
                _make_pen(color, 1.5, dashed=True),
                QBrush(Qt.BrushStyle.NoBrush),
            )
            snap.setZValue(_Z_WIP + 0.1)
            self._overlay_items.append(snap)

    def _draw_rect_wip(self, wip) -> None:
        color = _cat_color(wip.category_id)
        pen = _make_pen(color, 1.5, dashed=True)
        fill = _cat_color(wip.category_id, 38)
        x = min(wip.x0, wip.x1)
        y = min(wip.y0, wip.y1)
        w = abs(wip.x1 - wip.x0)
        h = abs(wip.y1 - wip.y0)
        item = self.addRect(QRectF(x, y, w, h), pen, QBrush(fill))
        item.setZValue(_Z_WIP)
        self._overlay_items.append(item)

    def _draw_sam2_overlays(self, state: AppState, fs) -> None:  # fs is SAM2FrameState
        # Confirmed box
        if fs.box is not None:
            x0, y0, x1, y1 = fs.box
            x, y = min(x0, x1), min(y0, y1)
            w, h = abs(x1 - x0), abs(y1 - y0)
            pen = _make_pen(QColor("#00FFFF"), 2.0, dashed=True)
            item = self.addRect(
                QRectF(x, y, w, h), pen, QBrush(Qt.BrushStyle.NoBrush)
            )
            item.setZValue(_Z_PROMPTS)
            self._overlay_items.append(item)
        # WIP box during drag
        if state.rect_wip is not None:
            self._draw_rect_wip(state.rect_wip)
        # Positive points (green) - scale with zoom for visibility
        if state.show_sam_points:
            for px, py in fs.pos_points:
                dot = self.addEllipse(
                    px - 15, py - 15, 30, 30,
                    _make_pen(QColor("white"), 2),
                    QBrush(QColor("#00FF00")),
                )
                dot.setZValue(_Z_PROMPTS)
                self._overlay_items.append(dot)
            # Negative points (red)
            for nx, ny in fs.neg_points:
                dot = self.addEllipse(
                    nx - 15, ny - 15, 30, 30,
                    _make_pen(QColor("white"), 2),
                    QBrush(QColor("#FF0000")),
                )
                dot.setZValue(_Z_PROMPTS)
                self._overlay_items.append(dot)
        # Mask overlay (red)
        if state.show_sam_masks and fs.current_mask is not None:
            alpha = int(state.sam_mask_alpha * 255)
            self._draw_mask_overlay(fs.current_mask, QColor(255, 0, 0, alpha))

    def _draw_sam3_overlays(self, state: AppState, fs) -> None:  # fs is SAM3FrameState
        # Confirmed box (orange)
        if fs.box is not None:
            x0, y0, x1, y1 = fs.box
            x, y = min(x0, x1), min(y0, y1)
            w, h = abs(x1 - x0), abs(y1 - y0)
            pen = _make_pen(QColor("#FFA500"), 2.0, dashed=True)
            item = self.addRect(
                QRectF(x, y, w, h), pen, QBrush(Qt.BrushStyle.NoBrush)
            )
            item.setZValue(_Z_PROMPTS)
            self._overlay_items.append(item)
        # WIP box
        if state.rect_wip is not None:
            self._draw_rect_wip(state.rect_wip)
        # Positive points (green) - scale with zoom for visibility
        if state.show_sam_points:
            for px, py in fs.pos_points:
                dot = self.addEllipse(
                    px - 15, py - 15, 30, 30,
                    _make_pen(QColor("white"), 2),
                    QBrush(QColor("#00FF00")),
                )
                dot.setZValue(_Z_PROMPTS)
                self._overlay_items.append(dot)
            # Negative points (red)
            for px, py in fs.neg_points:
                dot = self.addEllipse(
                    px - 15, py - 15, 30, 30,
                    _make_pen(QColor("white"), 2),
                    QBrush(QColor("#FF0000")),
                )
                dot.setZValue(_Z_PROMPTS)
                self._overlay_items.append(dot)
        # Mask overlay (red)
        if state.show_sam_masks and fs.current_mask is not None:
            alpha = int(state.sam_mask_alpha * 255)
            self._draw_mask_overlay(fs.current_mask, QColor(255, 0, 0, alpha))

    def _draw_mask_overlay(self, mask: np.ndarray, color: QColor) -> None:
        """Render a boolean/uint8 numpy mask as coloured polygon contours without outline."""
        m = mask
        if m.ndim > 2:
            m = m.squeeze()
            if m.ndim > 2:
                m = m[0] if m.shape[0] < m.shape[2] else m[:, :, 0]
        if m.ndim != 2:
            return
        m8 = np.ascontiguousarray(m, dtype=np.uint8)
        contours, _ = cv2.findContours(
            m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            if len(contour) < 3:
                continue
            pts = [QPointF(float(p[0][0]), float(p[0][1])) for p in contour]
            poly = QPolygonF(pts)
            # No outline (transparent pen), only fill
            pen = QPen(Qt.PenStyle.NoPen)
            fill_color = QColor(
                color.red(), color.green(), color.blue(), color.alpha()
            )
            item = self.addPolygon(poly, pen, QBrush(fill_color))
            item.setZValue(_Z_MASK_OVERLAY)
            self._overlay_items.append(item)
