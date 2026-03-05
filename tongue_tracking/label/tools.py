"""Mouse interaction tools for tt-label (Strategy/Tool pattern).

Each tool encapsulates the mouse behaviour for one interaction mode.
MainWindow delegates mouse events to the currently active tool.
"""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING, Protocol

from PySide6.QtCore import Qt

from .models import Annotation, CropROI

if TYPE_CHECKING:
    from .canvas import AnnotationCanvas
    from .session import VideoSession


# ======================================================================
# ToolContext protocol
# ======================================================================


class ToolContext(Protocol):
    """Narrow interface that tools use to interact with the application."""

    canvas: AnnotationCanvas

    @property
    def session(self) -> VideoSession | None: ...
    def view_scale(self) -> float: ...
    def request_sam2_predict(self) -> None: ...
    def refresh_canvas(self) -> None: ...
    def set_roi_preview(self, roi: CropROI | None) -> None: ...
    def status(self, msg: str, timeout: int = 2000) -> None: ...
    def ann_label_text(self) -> str: ...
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


def build_clamped_roi(
    frame_w: int, frame_h: int, cx: int, cy: int, w: int, h: int
) -> CropROI:
    """Build a CropROI centered at (cx, cy), clamped to frame bounds."""
    w = min(w, frame_w)
    h = min(h, frame_h)
    x = max(0, min(cx - w // 2, frame_w - w))
    y = max(0, min(cy - h // 2, frame_h - h))
    return CropROI(x=x, y=y, w=w, h=h)


class PlaceROITool(Tool):
    """Click to place ROI center on canvas."""

    def __init__(self, ctx: ToolContext, roi_w: int, roi_h: int) -> None:
        super().__init__(ctx)
        self._roi_w = roi_w
        self._roi_h = roi_h

    def activate(self) -> None:
        self.ctx.status("Click canvas to place ROI center", 0)

    def deactivate(self) -> None:
        self.ctx.set_roi_preview(None)

    def on_move(self, x, y) -> None:
        session = self.ctx.session
        if session is None:
            return
        roi = build_clamped_roi(
            session.vm.width,
            session.vm.height,
            int(x),
            int(y),
            self._roi_w,
            self._roi_h,
        )
        self.ctx.set_roi_preview(roi)

    def on_press(self, x, y, button, modifiers) -> None:
        if button != Qt.MouseButton.LeftButton:
            return
        session = self.ctx.session
        if session is None:
            return
        roi = build_clamped_roi(
            session.vm.width,
            session.vm.height,
            int(x),
            int(y),
            self._roi_w,
            self._roi_h,
        )
        self.ctx.set_roi_preview(None)
        session.set_crop_roi(roi)
        self.ctx.status(
            f"ROI placed: {roi.w}\u00d7{roi.h} at ({roi.x}, {roi.y})", 5000
        )
        self.ctx.refresh_canvas()
        self.ctx.restore_default_tool()


class SAM2PointTool(Tool):
    """SAM2 point tool: left=positive, right=negative, middle=delete."""

    def on_press(self, x, y, button, modifiers) -> None:
        session = self.ctx.session
        if session is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return

        # Middle click (or Ctrl+left): delete nearby point
        if button == Qt.MouseButton.MiddleButton or (
            button == Qt.MouseButton.LeftButton
            and modifiers & Qt.KeyboardModifier.ControlModifier
        ):
            threshold = 15.0 / max(self.ctx.view_scale(), 0.01)
            if session.remove_nearby_point(fi, x, y, threshold=threshold):
                self.ctx.request_sam2_predict()
                self.ctx.status("Deleted point", 1000)
            else:
                self.ctx.status("No point near click", 1000)
            return

        # Right click: negative point
        if button == Qt.MouseButton.RightButton:
            session.add_point(fi, x, y, negative=True)
            self.ctx.status("Added negative point (red)", 2000)
            session.select_frame(fi)
            self.ctx.request_sam2_predict()
            return

        # Left click: positive point
        if button == Qt.MouseButton.LeftButton:
            session.add_point(fi, x, y, negative=False)
            self.ctx.status("Added positive point (green)", 2000)
            session.select_frame(fi)
            self.ctx.request_sam2_predict()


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
            session = self.ctx.session
            if session is not None:
                fi = session.current_frame_index
                if fi is not None:
                    x0, y0 = self._start
                    session.set_box(fi, [x0, y0, x, y])
                    self.ctx.refresh_canvas()

    def on_release(self, x, y, button) -> None:
        if self._start is not None and button == Qt.MouseButton.LeftButton:
            x0, y0 = self._start
            self._start = None
            session = self.ctx.session
            if session is not None:
                fi = session.current_frame_index
                if fi is not None:
                    session.set_box(fi, [x0, y0, x, y])
                    self.ctx.status("Box set", 2000)
                    session.select_frame(fi)
                    self.ctx.request_sam2_predict()


class AnnotationPointTool(Tool):
    """Single-click to place a point annotation, then self-deactivate."""

    def activate(self) -> None:
        self.ctx.status("Click canvas to place point", 0)

    def on_press(self, x, y, button, modifiers) -> None:
        if button != Qt.MouseButton.LeftButton:
            return
        session = self.ctx.session
        if session is None:
            return
        label = self.ctx.ann_label_text()
        session.add_annotation(Annotation(label=label, kind="point", data=[[x, y]]))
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
            self._vertices.append([x, y])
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
        session = self.ctx.session
        if session is None:
            return
        label = self.ctx.ann_label_text()
        session.add_annotation(
            Annotation(label=label, kind="polygon", data=list(self._vertices))
        )
        self.ctx.status(f"Saved polygon annotation '{label}'", 3000)
        self._vertices = []
        self.ctx.restore_default_tool()
