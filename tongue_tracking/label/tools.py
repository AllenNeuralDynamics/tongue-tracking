"""Mouse interaction tools for tt-label (Strategy/Tool pattern).

Each tool encapsulates the mouse behaviour for one interaction mode.
MainWindow delegates mouse events to the currently active tool.
"""

from __future__ import annotations

import math
from abc import ABC
from typing import TYPE_CHECKING, Protocol

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPen

from .io import save_roi_json
from .models import CropROI

if TYPE_CHECKING:
    from .canvas import AnnotationCanvas
    from .dataset import DatasetStore
    from .models import AppState, SAM2FrameState, VideoSettings
    from .video import VideoManager


def _dist(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)


# ======================================================================
# ToolContext protocol
# ======================================================================


class ToolContext(Protocol):
    """Narrow interface that tools use to interact with the application."""

    canvas: AnnotationCanvas
    state: AppState
    dataset: DatasetStore

    @property
    def vm(self) -> VideoManager | None: ...

    def active_video(self) -> VideoSettings | None: ...
    def current_frame_index(self) -> int | None: ...
    def canvas_to_fullframe(self, x: float, y: float) -> tuple[float, float]: ...
    def canvas_offset(self) -> tuple[float, float]: ...
    def get_sam2_frame_state(self) -> SAM2FrameState | None: ...
    def sam2_predict(self) -> None: ...
    def refresh_canvas(self) -> None: ...
    def refresh_stack_list(self) -> None: ...
    def refresh_annotations_list(self) -> None: ...
    def decode_current_frame(self) -> None: ...
    def status(self, msg: str, timeout: int = 2000) -> None: ...
    def ann_label_text(self) -> str: ...
    def store_annotation(self, label: str, kind: str, pts: list[list[float]]) -> None: ...
    def restore_default_tool(self) -> None: ...


# ======================================================================
# Base class
# ======================================================================


class Tool(ABC):
    """Base class for mouse interaction tools."""

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    def activate(self) -> None:
        """Called when this tool becomes the active tool."""

    def deactivate(self) -> None:
        """Called when this tool is replaced by another tool."""

    def on_press(
        self,
        x: float,
        y: float,
        button: Qt.MouseButton,
        modifiers: Qt.KeyboardModifiers,
    ) -> None:
        """Handle mouse press."""

    def on_move(self, x: float, y: float) -> None:
        """Handle mouse move."""

    def on_release(self, x: float, y: float, button: Qt.MouseButton) -> None:
        """Handle mouse release."""

    @property
    def polygon_in_progress(self) -> list[list[float]] | None:
        """Return in-progress polygon vertices, if any."""
        return None


# ======================================================================
# Tool implementations
# ======================================================================


class CropTool(Tool):
    """Drag to draw a crop ROI rectangle."""

    def __init__(self, ctx: ToolContext) -> None:
        super().__init__(ctx)
        self._start: tuple[float, float] | None = None
        self._preview_item = None

    def activate(self) -> None:
        self.ctx.status("Drag to draw crop ROI rectangle", 0)

    def deactivate(self) -> None:
        self._clear_preview()

    def on_press(self, x, y, button, modifiers) -> None:
        if button == Qt.MouseButton.LeftButton:
            self._start = (x, y)
            self.ctx.status("Drag to draw ROI...", 0)

    def on_move(self, x, y) -> None:
        if self._start is not None:
            self._clear_preview()
            x0, y0 = self._start
            rx, ry = min(x0, x), min(y0, y)
            rw, rh = abs(x - x0), abs(y - y0)
            pen = QPen(QColor("#FFFF00"), 1.0)
            pen.setStyle(Qt.PenStyle.DashLine)
            self._preview_item = self.ctx.canvas.addRect(
                QRectF(rx, ry, rw, rh), pen
            )
            self._preview_item.setZValue(10.0)

    def on_release(self, x, y, button) -> None:
        if self._start is None or button != Qt.MouseButton.LeftButton:
            return

        x0, y0 = self._start
        self._start = None
        self._clear_preview()

        # Require a minimum drag distance
        if abs(x - x0) < 4 or abs(y - y0) < 4:
            self.ctx.status("Drag cancelled (too small)", 2000)
            self.ctx.restore_default_tool()
            return

        roi_x = int(min(x0, x))
        roi_y = int(min(y0, y))
        roi_w = int(abs(x - x0))
        roi_h = int(abs(y - y0))

        # Clamp to frame boundaries
        if self.ctx.vm:
            fi = self.ctx.current_frame_index()
            frame = self.ctx.vm.get_frame(fi)
            if frame is not None:
                frame_h, frame_w = frame.shape[:2]
                roi_x = max(0, min(roi_x, frame_w - 1))
                roi_y = max(0, min(roi_y, frame_h - 1))
                roi_w = min(roi_w, frame_w - roi_x)
                roi_h = min(roi_h, frame_h - roi_y)

        vs = self.ctx.active_video()
        if vs:
            roi = CropROI(x=roi_x, y=roi_y, w=roi_w, h=roi_h)
            self.ctx.state.crop_rois[vs.video_path] = roi
            save_roi_json(self.ctx.state.crop_rois)
            self.ctx.status(
                f"Crop ROI set: {roi_w}\u00d7{roi_h} at ({roi_x}, {roi_y})", 5000
            )
            self.ctx.refresh_canvas()

        self.ctx.restore_default_tool()

    def _clear_preview(self) -> None:
        if self._preview_item is not None:
            self.ctx.canvas.removeItem(self._preview_item)
            self._preview_item = None


class SAM2PointTool(Tool):
    """Default SAM2 tool: left-click adds points, right-click deletes."""

    def on_press(self, x, y, button, modifiers) -> None:
        vs = self.ctx.active_video()
        fi = self.ctx.current_frame_index()
        if vs is None or fi is None:
            return

        fs = self.ctx.get_sam2_frame_state()
        if fs is None:
            return

        # Right click: delete nearby point
        if button == Qt.MouseButton.RightButton:
            for pts_list in [fs.pos_points, fs.neg_points]:
                for i, pt in enumerate(pts_list):
                    if _dist(x, y, pt[0], pt[1]) < 15:
                        pts_list.pop(i)
                        self.ctx.sam2_predict()
                        self.ctx.status("Deleted point", 1000)
                        return
            self.ctx.status("No point near click", 1000)
            return

        if button == Qt.MouseButton.LeftButton:
            is_negative = modifiers & Qt.KeyboardModifier.ControlModifier
            if is_negative:
                fs.neg_points.append((x, y))
                self.ctx.status("Added negative point (red)", 2000)
            else:
                fs.pos_points.append((x, y))
                self.ctx.status("Added positive point (green)", 2000)

            # Auto-add this frame to label stack
            label_stack = self.ctx.state.label_stack.setdefault(vs.video_path, [])
            if fi not in label_stack:
                label_stack.append(fi)
                label_stack.sort()
                self.ctx.refresh_stack_list()
                self.ctx.status(f"Added frame {fi} to label stack", 2000)

            self.ctx.sam2_predict()


class SAM2BoxTool(Tool):
    """SAM2 box drawing: drag to draw a bounding box."""

    def __init__(self, ctx: ToolContext) -> None:
        super().__init__(ctx)
        self._start: tuple[float, float] | None = None

    def on_press(self, x, y, button, modifiers) -> None:
        if button == Qt.MouseButton.LeftButton:
            self._start = (x, y)
            self.ctx.status("Drag to draw box...", 0)

    def on_move(self, x, y) -> None:
        if self._start is not None:
            fs = self.ctx.get_sam2_frame_state()
            if fs is not None:
                x0, y0 = self._start
                fs.box = [x0, y0, x, y]
                self.ctx.refresh_canvas()

    def on_release(self, x, y, button) -> None:
        if self._start is not None and button == Qt.MouseButton.LeftButton:
            x0, y0 = self._start
            self._start = None
            fs = self.ctx.get_sam2_frame_state()
            if fs is not None:
                fs.box = [x0, y0, x, y]
                self.ctx.status("Box set", 2000)

                # Auto-add to label stack
                vs = self.ctx.active_video()
                fi = self.ctx.current_frame_index()
                if vs and fi is not None:
                    label_stack = self.ctx.state.label_stack.setdefault(
                        vs.video_path, []
                    )
                    if fi not in label_stack:
                        label_stack.append(fi)
                        label_stack.sort()
                        self.ctx.refresh_stack_list()

                self.ctx.sam2_predict()


class AnnotationPointTool(Tool):
    """Single-click to place a point annotation, then self-deactivate."""

    def activate(self) -> None:
        self.ctx.status("Click canvas to place point", 0)

    def on_press(self, x, y, button, modifiers) -> None:
        if button != Qt.MouseButton.LeftButton:
            return
        label = self.ctx.ann_label_text()
        fx, fy = self.ctx.canvas_to_fullframe(x, y)
        self.ctx.store_annotation(label, "point", [[fx, fy]])
        self.ctx.status(f"Saved point annotation '{label}'", 3000)
        self.ctx.restore_default_tool()


class AnnotationPolygonTool(Tool):
    """Click to add vertices; right-click to finalize polygon."""

    def __init__(self, ctx: ToolContext) -> None:
        super().__init__(ctx)
        self._vertices: list[list[float]] = []

    def activate(self) -> None:
        self.ctx.status("Click to add vertices; right-click to finish", 0)

    def deactivate(self) -> None:
        self._vertices = []
        self.ctx.refresh_canvas()

    @property
    def polygon_in_progress(self) -> list[list[float]] | None:
        return self._vertices or None

    def on_press(self, x, y, button, modifiers) -> None:
        if button == Qt.MouseButton.LeftButton:
            fx, fy = self.ctx.canvas_to_fullframe(x, y)
            self._vertices.append([fx, fy])
            self.ctx.refresh_canvas()
            self.ctx.status(
                f"Polygon: {len(self._vertices)} vertices \u2014 right-click to finish",
                0,
            )
        elif button == Qt.MouseButton.RightButton:
            self._finalize()

    def _finalize(self) -> None:
        if len(self._vertices) < 3:
            self.ctx.status("Need at least 3 points for a polygon", 2000)
            return
        label = self.ctx.ann_label_text()
        self.ctx.store_annotation(label, "polygon", list(self._vertices))
        self.ctx.status(f"Saved polygon annotation '{label}'", 3000)
        self._vertices = []
        self.ctx.restore_default_tool()
