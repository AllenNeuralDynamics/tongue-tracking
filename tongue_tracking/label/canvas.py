"""Simplified AnnotationCanvas - SAM2 only."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QBrush, QColor, QPen, QPixmap, QPolygonF, QImage, QFont
from PySide6.QtWidgets import (
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsItem,
    QGraphicsTextItem,
)


_Z_FRAME = 0.0
_Z_MASK_OVERLAY = 1.5
_Z_PROMPTS = 2.5
_Z_ANNOTATIONS = 3.5


# Deterministic palette: maps label names to distinct colours
_LABEL_PALETTE = [
    "#FF6B35",  # orange
    "#00D9FF",  # cyan
    "#FFE033",  # yellow
    "#B14FFF",  # purple
    "#33FF99",  # mint
    "#FF3399",  # hot-pink
    "#66AAFF",  # sky-blue
    "#FF9933",  # amber
]


def _label_color(label: str) -> QColor:
    """Return a stable QColor for *label* based on its string hash."""
    idx = hash(label) % len(_LABEL_PALETTE)
    return QColor(_LABEL_PALETTE[idx])


def _make_pen(color: QColor, width: float = 1.5, dashed: bool = False) -> QPen:
    pen = QPen(color, width)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    return pen


def _bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    """Convert BGR numpy array to QPixmap."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    img = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img.copy())


class AnnotationCanvas(QGraphicsScene):
    """Simplified canvas for SAM2 overlays only."""

    def __init__(self) -> None:
        super().__init__()
        self._frame_item: QGraphicsPixmapItem | None = None
        self._overlay_items: list = []

    def set_image(self, bgr: np.ndarray) -> None:
        """Display a BGR numpy frame."""
        px = _bgr_to_pixmap(bgr)
        if self._frame_item is None:
            self._frame_item = QGraphicsPixmapItem(px)
            self._frame_item.setZValue(_Z_FRAME)
            self.addItem(self._frame_item)
        else:
            self._frame_item.setPixmap(px)
        self.setSceneRect(self._frame_item.boundingRect())

    def clear_frame(self) -> None:
        """Remove all items."""
        self.clear()
        self._frame_item = None
        self._overlay_items = []

    def refresh_annotations(
        self,
        sam2_frame_state=None,
        show_sam_points: bool = True,
        show_sam_masks: bool = True,
        sam_mask_alpha: float = 0.4,
        mask_color: QColor | None = None,
        display_mask: object | None = None,
        background_mask: object | None = None,
        background_mask_color: QColor | None = None,
        annotations: list | None = None,
        polygon_in_progress: list | None = None,
        crop_roi=None,
        preview_roi=None,
    ) -> None:
        """Rebuild SAM2 overlays, crop ROI, and user annotations.

        All coordinates are in scene (= full-frame) pixels.
        *display_mask* overrides ``fs.current_mask`` for rendering when set.
        *background_mask* is drawn underneath the primary mask (e.g. dataset
        mask shown alongside a prediction during review).
        """
        self._clear_overlays()

        if crop_roi is not None:
            self._draw_crop_roi(crop_roi)

        if preview_roi is not None:
            self._draw_preview_roi(preview_roi)

        if sam2_frame_state is not None:
            self._draw_sam2_overlays(
                sam2_frame_state,
                show_sam_points,
                show_sam_masks,
                sam_mask_alpha,
                mask_color,
                display_mask,
                background_mask,
                background_mask_color,
            )

        if annotations:
            self._draw_annotations(annotations)

        if polygon_in_progress:
            self._draw_polygon_in_progress(polygon_in_progress)

    def _clear_overlays(self) -> None:
        for item in self._overlay_items:
            self.removeItem(item)
        self._overlay_items = []

    def _add(self, item, z: float) -> None:
        # Item is already added to scene by addRect/addEllipse/addPolygon
        # We just need to set z-value and track it for cleanup
        item.setZValue(z)
        self._overlay_items.append(item)

    def _draw_sam2_overlays(
        self,
        fs,  # SAM2FrameState
        show_points: bool,
        show_masks: bool,
        mask_alpha: float,
        mask_color: QColor | None = None,
        display_mask: object | None = None,
        background_mask: object | None = None,
        background_mask_color: QColor | None = None,
    ) -> None:
        # Box (cyan dashed)
        if fs.box is not None:
            x0, y0, x1, y1 = fs.box
            x, y = min(x0, x1), min(y0, y1)
            w, h = abs(x1 - x0), abs(y1 - y0)
            pen = _make_pen(QColor("#00FFFF"), 2.0, dashed=True)
            item = self.addRect(QRectF(x, y, w, h), pen, QBrush(Qt.BrushStyle.NoBrush))
            self._add(item, _Z_PROMPTS)

        # Points
        if show_points:
            # Positive points (green, 10×10 dots - 5px radius)
            for px, py in fs.pos_points:
                dot = self.addEllipse(
                    -5,
                    -5,
                    10,
                    10,  # Centered at origin with 5px radius
                    _make_pen(QColor("white"), 1),
                    QBrush(QColor("#00FF00")),
                )
                dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                dot.setPos(px, py)  # Position in scene coordinates
                self._add(dot, _Z_PROMPTS)

            # Negative points (red, 10×10 dots - 5px radius)
            for nx, ny in fs.neg_points:
                dot = self.addEllipse(
                    -5,
                    -5,
                    10,
                    10,  # Centered at origin with 5px radius
                    _make_pen(QColor("white"), 1),
                    QBrush(QColor("#FF0000")),
                )
                dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                dot.setPos(nx, ny)  # Position in scene coordinates
                self._add(dot, _Z_PROMPTS)

        # Background mask (e.g., dataset mask shown alongside prediction)
        if show_masks and background_mask is not None:
            alpha = int(mask_alpha * 255)
            if background_mask_color is not None:
                bg_color = QColor(background_mask_color)
                bg_color.setAlpha(alpha)
            else:
                bg_color = QColor(255, 0, 0, alpha)
            self._draw_mask_overlay(np.asarray(background_mask), bg_color)

        # Mask overlay — display_mask overrides fs.current_mask when set
        mask = display_mask if display_mask is not None else fs.current_mask
        if show_masks and mask is not None:
            alpha = int(mask_alpha * 255)
            if mask_color is not None:
                color = QColor(mask_color)
                color.setAlpha(alpha)
            else:
                color = QColor(255, 0, 0, alpha)
            self._draw_mask_overlay(np.asarray(mask), color)

    def _draw_crop_roi(self, roi) -> None:
        """Draw the crop ROI as a thin yellow rectangle overlay."""
        pen = _make_pen(QColor("#FFFF00"), 1.0)
        item = self.addRect(
            QRectF(roi.x, roi.y, roi.w, roi.h), pen, QBrush(Qt.BrushStyle.NoBrush)
        )
        self._add(item, _Z_PROMPTS)

    def _draw_preview_roi(self, roi) -> None:
        """Draw a dashed ROI preview while the user is positioning it."""
        pen = _make_pen(QColor("#FFD54A"), 2.0, dashed=True)
        item = self.addRect(
            QRectF(roi.x, roi.y, roi.w, roi.h), pen, QBrush(Qt.BrushStyle.NoBrush)
        )
        self._add(item, _Z_PROMPTS)

    def _draw_mask_overlay(self, mask: np.ndarray, color: QColor) -> None:
        """Render mask as colored polygon contours without outline."""
        m = mask
        if m.ndim > 2:
            m = m.squeeze()
            if m.ndim > 2:
                m = m[0] if m.shape[0] < m.shape[2] else m[:, :, 0]
        if m.ndim != 2:
            return

        m8 = np.ascontiguousarray(m, dtype=np.uint8)
        contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            if len(contour) < 3:
                continue
            pts = [QPointF(float(p[0][0]), float(p[0][1])) for p in contour]
            poly = QPolygonF(pts)
            pen = QPen(Qt.PenStyle.NoPen)
            fill_color = QColor(color.red(), color.green(), color.blue(), color.alpha())
            item = self.addPolygon(poly, pen, QBrush(fill_color))
            self._add(item, _Z_MASK_OVERLAY)

    # ------------------------------------------------------------------ #
    # Annotations                                                          #
    # ------------------------------------------------------------------ #

    def _draw_annotations(self, annotations: list) -> None:
        """Draw all saved annotations in scene coordinates."""
        for ann in annotations:
            color = _label_color(ann.label)
            pts = ann.data
            if ann.kind == "point" and pts:
                self._draw_ann_point(pts[0][0], pts[0][1], ann.label, color)
            elif ann.kind == "polygon" and len(pts) >= 2:
                self._draw_ann_polygon(pts, ann.label, color)

    def _draw_polygon_in_progress(self, pts: list) -> None:
        """Draw an unfinished polygon while the user is still placing vertices."""
        if not pts:
            return
        color = QColor("#FFFF00")

        pen = _make_pen(color, 1.5, dashed=True)
        # Draw edges
        for i in range(len(pts) - 1):
            line = self.addLine(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], pen)
            self._add(line, _Z_ANNOTATIONS)
        # Draw vertex dots
        for p in pts:
            dot = self.addEllipse(-4, -4, 8, 8, _make_pen(color, 1), QBrush(color))
            dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            dot.setPos(p[0], p[1])
            self._add(dot, _Z_ANNOTATIONS)

    def _draw_ann_point(self, x: float, y: float, label: str, color: QColor) -> None:
        outer = self.addEllipse(
            -6, -6, 12, 12, _make_pen(color, 2), QBrush(Qt.BrushStyle.NoBrush)
        )
        outer.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        outer.setPos(x, y)
        self._add(outer, _Z_ANNOTATIONS)

        inner = self.addEllipse(-3, -3, 6, 6, _make_pen(color, 1), QBrush(color))
        inner.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        inner.setPos(x, y)
        self._add(inner, _Z_ANNOTATIONS)

        self._add_ann_label(x, y, label, color, offset_y=-12)

    def _draw_ann_polygon(
        self, pts_canvas: list[list[float]], label: str, color: QColor
    ) -> None:
        q_pts = [QPointF(p[0], p[1]) for p in pts_canvas]
        fill = QColor(color.red(), color.green(), color.blue(), 50)
        item = self.addPolygon(QPolygonF(q_pts), _make_pen(color, 1.8), QBrush(fill))
        self._add(item, _Z_ANNOTATIONS)

        # Label at centroid
        cx = sum(p[0] for p in pts_canvas) / len(pts_canvas)
        cy = sum(p[1] for p in pts_canvas) / len(pts_canvas)
        self._add_ann_label(cx, cy, label, color, offset_y=0)

    def _add_ann_label(
        self, x: float, y: float, text: str, color: QColor, offset_y: float = 0
    ) -> None:
        t: QGraphicsTextItem = self.addText(text)
        font = QFont()
        font.setPointSize(7)
        font.setBold(True)
        t.setFont(font)
        t.setDefaultTextColor(color)
        t.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        t.setPos(x + 6, y + offset_y)
        t.setZValue(_Z_ANNOTATIONS)
        self._overlay_items.append(t)
