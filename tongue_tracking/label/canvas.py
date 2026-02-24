"""Simplified AnnotationCanvas - SAM2 only."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QBrush, QColor, QPen, QPixmap, QPolygonF, QImage
from PySide6.QtWidgets import QGraphicsScene, QGraphicsPixmapItem, QGraphicsItem


_Z_FRAME = 0.0
_Z_MASK_OVERLAY = 1.5
_Z_PROMPTS = 2.5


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
    ) -> None:
        """Rebuild SAM2 overlays."""
        self._clear_overlays()

        if sam2_frame_state is not None:
            self._draw_sam2_overlays(
                sam2_frame_state,
                show_sam_points,
                show_sam_masks,
                sam_mask_alpha,
            )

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
                    -5, -5, 10, 10,  # Centered at origin with 5px radius
                    _make_pen(QColor("white"), 1),
                    QBrush(QColor("#00FF00")),
                )
                dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                dot.setPos(px, py)  # Position in scene coordinates
                self._add(dot, _Z_PROMPTS)

            # Negative points (red, 10×10 dots - 5px radius)
            for nx, ny in fs.neg_points:
                dot = self.addEllipse(
                    -5, -5, 10, 10,  # Centered at origin with 5px radius
                    _make_pen(QColor("white"), 1),
                    QBrush(QColor("#FF0000")),
                )
                dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                dot.setPos(nx, ny)  # Position in scene coordinates
                self._add(dot, _Z_PROMPTS)

        # Mask overlay (red)
        if show_masks and fs.current_mask is not None:
            alpha = int(mask_alpha * 255)
            self._draw_mask_overlay(fs.current_mask, QColor(255, 0, 0, alpha))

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
