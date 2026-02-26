"""tt-label: Simplified SAM2-only annotation tool."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QLineEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .canvas import AnnotationCanvas
from .io import load_roi_json, save_roi_json
from .models import Annotation, AppState, CropROI, SAM2FrameState, VideoSettings
from .video import VideoManager


def _dist(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)


class FrameListItem(QWidget):
    """Custom widget for list items with a delete button."""

    delete_clicked = Signal(int)  # emits frame index

    def __init__(self, frame_index: int, parent=None):
        super().__init__(parent)
        self.frame_index = frame_index

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(8)

        label = QLabel(f"Frame {frame_index}")
        layout.addWidget(label, stretch=1)

        delete_btn = QPushButton("🗑")
        delete_btn.setFixedSize(24, 24)
        delete_btn.setStyleSheet("QPushButton { font-size: 14px; padding: 0; }")
        delete_btn.clicked.connect(lambda: self.delete_clicked.emit(self.frame_index))
        layout.addWidget(delete_btn)


class _Worker(QThread):
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self.finished.emit(self._fn())
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))


class AnnotationView(QGraphicsView):
    """Graphics view with zoom support."""

    mouse_pressed = Signal(float, float, Qt.MouseButton, Qt.KeyboardModifiers)
    mouse_released = Signal(float, float, Qt.MouseButton)
    mouse_moved = Signal(float, float)

    def __init__(self, scene: AnnotationCanvas, parent=None) -> None:
        super().__init__(scene, parent)
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self._user_zoomed = False

    def _scene_pos(self, event) -> tuple[float, float]:
        pt = self.mapToScene(event.position().toPoint())
        return float(pt.x()), float(pt.y())

    def mousePressEvent(self, event) -> None:
        x, y = self._scene_pos(event)
        self.mouse_pressed.emit(x, y, event.button(), event.modifiers())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        x, y = self._scene_pos(event)
        self.mouse_released.emit(x, y, event.button())
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event) -> None:
        x, y = self._scene_pos(event)
        self.mouse_moved.emit(x, y)
        super().mouseMoveEvent(event)

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)
        self._user_zoomed = True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if (
            not self._user_zoomed
            and self.scene()
            and not self.scene().sceneRect().isEmpty()
        ):
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def reset_zoom(self) -> None:
        if self.scene() and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._user_zoomed = False


class HorizontalSlider(QSlider):
    """Custom QSlider that uses Left/Right arrow keys for navigation instead of Up/Down."""

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)

    def keyPressEvent(self, event):
        """Override to use Left/Right keys instead of Up/Down."""
        if event.key() == Qt.Key.Key_Left:
            # Move left (decrease value)
            self.setValue(self.value() - self.singleStep())
            event.accept()
        elif event.key() == Qt.Key.Key_Right:
            # Move right (increase value)
            self.setValue(self.value() + self.singleStep())
            event.accept()
        elif event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            # Ignore Up/Down keys
            event.ignore()
        else:
            # Pass other keys to parent
            super().keyPressEvent(event)


class MainWindow(QMainWindow):
    """Simplified SAM2-only annotation tool."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("tt-label (SAM2-only)")

        # State
        self.state = AppState()
        self._vm: Optional[VideoManager] = None
        self._img_w = 0
        self._img_h = 0
        self._crop_mode = False  # Whether we're in crop ROI selection mode
        self._crop_start: Optional[tuple[float, float]] = None
        self._roi_hidden = (
            False  # Whether to hide ROI visualization (but keep the record)
        )
        self._crop_rect_item = None  # Visual feedback rectangle during crop selection

        # Annotation pick state
        self._annotation_mode: Optional[str] = None  # "point" | "polygon" | None
        self._polygon_in_progress: list[list[float]] = []

        # SAM2 loading worker / dialog (kept alive during async load)
        self._sam2_worker: Optional[_Worker] = None
        self._sam2_loading_dialog = None

        # Load ROIs from roi.json
        self.state.crop_rois = load_roi_json()

        # UI
        self._build_ui()
        self._connect_signals()
        self._apply_shortcuts()

        # Load workspace
        self._load_workspace()

        # Show maximized
        self.showMaximized()

    # ======================================================================
    # UI Construction
    # ======================================================================

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Toolbar
        self.toolbar = QToolBar()
        self.toolbar.setMovable(False)
        layout.addWidget(self.toolbar)
        self._build_toolbar()

        # Main splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 0)
        layout.addWidget(splitter, stretch=1)

        # Timeline
        layout.addWidget(self._build_timeline())

        self.statusBar().showMessage("Ready")

    def _build_toolbar(self) -> None:
        """Simplified toolbar."""
        # ROI Size Configuration
        self.toolbar.addWidget(QLabel("ROI Size:"))

        self.roi_width_spin = QSpinBox()
        self.roi_width_spin.setRange(16, 2048)
        self.roi_width_spin.setValue(64)
        self.roi_width_spin.setPrefix("W: ")
        self.roi_width_spin.setToolTip("ROI width in pixels")
        self.toolbar.addWidget(self.roi_width_spin)

        self.roi_height_spin = QSpinBox()
        self.roi_height_spin.setRange(16, 2048)
        self.roi_height_spin.setValue(64)
        self.roi_height_spin.setPrefix("H: ")
        self.roi_height_spin.setToolTip("ROI height in pixels")
        self.toolbar.addWidget(self.roi_height_spin)

        self.toolbar.addSeparator()

        # ROI Controls
        crop_btn = QPushButton("Set Crop ROI")
        crop_btn.setCheckable(True)
        crop_btn.setToolTip("Click to place ROI at cursor position")
        crop_btn.clicked.connect(self._toggle_crop_mode)
        self.toolbar.addWidget(crop_btn)
        self._crop_btn = crop_btn

        hide_roi_btn = QPushButton("Hide ROI")
        hide_roi_btn.setCheckable(True)
        hide_roi_btn.setToolTip("Toggle ROI visualization (keeps ROI record)")
        hide_roi_btn.clicked.connect(self._toggle_hide_roi)
        self.toolbar.addWidget(hide_roi_btn)
        self._hide_roi_btn = hide_roi_btn

        clear_roi_btn = QPushButton("Clear ROI")
        clear_roi_btn.setToolTip("Remove ROI for current video")
        clear_roi_btn.clicked.connect(self._clear_roi)
        self.toolbar.addWidget(clear_roi_btn)

        self.toolbar.addSeparator()

        export_btn = QPushButton("Export Dataset")
        export_btn.clicked.connect(self._export_dataset)
        self.toolbar.addWidget(export_btn)

    def _build_left_panel(self) -> QWidget:
        """Video list."""
        w = QWidget()
        w.setMinimumWidth(180)
        w.setMaximumWidth(280)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        layout.addWidget(QLabel("Videos"))
        self.video_list = QListWidget()
        self.video_list.itemClicked.connect(self._on_video_selected)
        layout.addWidget(self.video_list)

        add_btn = QPushButton("Add Video...")
        add_btn.clicked.connect(self._add_video_dialog)
        layout.addWidget(add_btn)

        return w

    def _build_center_panel(self) -> QWidget:
        """Canvas."""
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = AnnotationCanvas()
        self.view = AnnotationView(self.canvas)
        self.view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self.view, stretch=1)

        return w

    def _build_right_panel(self) -> QWidget:
        """Simplified panel - Label Stack and SAM2 only."""
        w = QWidget()
        w.setMinimumWidth(220)
        w.setMaximumWidth(360)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget, stretch=1)

        # Label stack tab
        stack_tab = self._build_stack_tab()
        self.tab_widget.addTab(stack_tab, "Label Stack")

        # SAM2 tab (always enabled)
        sam2_tab = self._build_sam2_tab()
        self.tab_widget.addTab(sam2_tab, "SAM2")

        # Annotations tab
        ann_tab = self._build_annotations_tab()
        self.tab_widget.addTab(ann_tab, "Annotations")

        return w

    def _build_stack_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add Frame [A]")
        add_btn.clicked.connect(self._add_frame_to_stack)
        btn_row.addWidget(add_btn)
        layout.addLayout(btn_row)

        # Toggle between all frames and label frames
        self.only_label_frames_cb = QCheckBox("Seek Only Label Frames")
        self.only_label_frames_cb.setToolTip(
            "Toggle between all frames and only label stack frames"
        )
        self.only_label_frames_cb.stateChanged.connect(self._on_label_frames_toggle)
        layout.addWidget(self.only_label_frames_cb)

        # Automatic frame addition
        auto_group = QGroupBox("Auto-add Frames")
        auto_layout = QVBoxLayout(auto_group)
        auto_layout.setContentsMargins(4, 4, 4, 4)

        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Method:"))
        self.auto_method_combo = QComboBox()
        self.auto_method_combo.addItems(["Random", "Slice"])
        self.auto_method_combo.currentIndexChanged.connect(self._on_auto_method_changed)
        method_row.addWidget(self.auto_method_combo)
        auto_layout.addLayout(method_row)

        param_row = QHBoxLayout()
        self.auto_param_label = QLabel("Count:")
        param_row.addWidget(self.auto_param_label)
        self.auto_param_spin = QSpinBox()
        self.auto_param_spin.setRange(1, 10000)
        self.auto_param_spin.setValue(10)
        param_row.addWidget(self.auto_param_spin)
        auto_layout.addLayout(param_row)

        auto_btn = QPushButton("Add Frames")
        auto_btn.clicked.connect(self._auto_add_frames)
        auto_layout.addWidget(auto_btn)

        layout.addWidget(auto_group)

        self.stack_list = QListWidget()
        self.stack_list.itemClicked.connect(self._on_stack_item_clicked)
        layout.addWidget(self.stack_list)

        return w

    def _build_sam2_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        self.btn_sam2 = QPushButton("Enable SAM2")
        self.btn_sam2.setCheckable(True)
        self.btn_sam2.clicked.connect(self._toggle_sam2)
        layout.addWidget(self.btn_sam2)

        hint = QLabel(
            "Click: positive point\\nCtrl+click: negative point\\nShift+click: box mode"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.btn_sam2_draw_box = QPushButton("Draw Box")
        self.btn_sam2_draw_box.setCheckable(True)
        self.btn_sam2_draw_box.clicked.connect(self._sam2_toggle_draw_box)
        layout.addWidget(self.btn_sam2_draw_box)

        # Visualization controls
        vis_group = QGroupBox("Visualization")
        vis_layout = QVBoxLayout()

        self.sam2_show_points_cb = QCheckBox("Show Points")
        self.sam2_show_points_cb.setChecked(True)
        self.sam2_show_points_cb.toggled.connect(self._on_sam_show_points_toggled)
        vis_layout.addWidget(self.sam2_show_points_cb)

        self.sam2_show_masks_cb = QCheckBox("Show Masks")
        self.sam2_show_masks_cb.setChecked(True)
        self.sam2_show_masks_cb.toggled.connect(self._on_sam_show_masks_toggled)
        vis_layout.addWidget(self.sam2_show_masks_cb)

        alpha_layout = QHBoxLayout()
        alpha_layout.addWidget(QLabel("Mask Alpha:"))
        self.sam_alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.sam_alpha_slider.setRange(0, 100)
        self.sam_alpha_slider.setValue(40)
        self.sam_alpha_slider.valueChanged.connect(self._on_sam_alpha_changed)
        alpha_layout.addWidget(self.sam_alpha_slider)
        self.sam_alpha_label = QLabel("40%")
        alpha_layout.addWidget(self.sam_alpha_label)
        vis_layout.addLayout(alpha_layout)

        vis_group.setLayout(vis_layout)
        layout.addWidget(vis_group)

        form = QFormLayout()
        self.sam2_max_frames_spin = QSpinBox()
        self.sam2_max_frames_spin.setRange(1, 10000)
        self.sam2_max_frames_spin.setValue(10)
        form.addRow("Max frames:", self.sam2_max_frames_spin)

        self.sam2_quality_spin = QDoubleSpinBox()
        self.sam2_quality_spin.setRange(0.0, 1.0)
        self.sam2_quality_spin.setSingleStep(0.05)
        self.sam2_quality_spin.setValue(0.95)
        form.addRow("Quality threshold:", self.sam2_quality_spin)
        layout.addLayout(form)

        layout.addWidget(QPushButton("Propagate [P]", clicked=self._sam2_propagate))
        layout.addWidget(QPushButton("Clear Prompts [C]", clicked=self._sam2_clear))
        layout.addWidget(
            QPushButton("Clear Propagated", clicked=self._sam2_clear_propagated)
        )
        layout.addWidget(
            QPushButton(
                "Add Propagated to Labeled",
                clicked=self._sam2_add_propagated_to_labeled,
            )
        )
        layout.addWidget(
            QPushButton(
                "Refresh All Predictions",
                clicked=self._sam2_refresh_all_predictions,
                toolTip="Re-run SAM2 on every label-stack frame that has stored prompts and re-export to dataset.",
            )
        )

        layout.addWidget(QLabel("Propagated frames:"))
        self.sam2_prop_list = QListWidget()
        layout.addWidget(self.sam2_prop_list)

        return w

    def _build_annotations_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Label input
        lbl_row = QHBoxLayout()
        lbl_row.addWidget(QLabel("Label:"))
        self.ann_label_edit = QLineEdit()
        self.ann_label_edit.setPlaceholderText("e.g. spout, eye …")
        lbl_row.addWidget(self.ann_label_edit)
        layout.addLayout(lbl_row)

        # Pick buttons
        pick_row = QHBoxLayout()
        self.btn_pick_point = QPushButton("Pick Point")
        self.btn_pick_point.setCheckable(True)
        self.btn_pick_point.clicked.connect(lambda: self._set_annotation_mode("point"))
        pick_row.addWidget(self.btn_pick_point)

        self.btn_pick_polygon = QPushButton("Pick Polygon")
        self.btn_pick_polygon.setCheckable(True)
        self.btn_pick_polygon.clicked.connect(lambda: self._set_annotation_mode("polygon"))
        pick_row.addWidget(self.btn_pick_polygon)
        layout.addLayout(pick_row)

        # Polygon hint / finalize row (only relevant in polygon mode)
        poly_row = QHBoxLayout()
        self.ann_polygon_hint = QLabel("Right-click to finish polygon")
        self.ann_polygon_hint.setStyleSheet("color: #888; font-size: 10px;")
        self.ann_polygon_hint.setVisible(False)
        poly_row.addWidget(self.ann_polygon_hint)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setFixedWidth(54)
        cancel_btn.clicked.connect(self._cancel_annotation_mode)
        poly_row.addWidget(cancel_btn)
        layout.addLayout(poly_row)

        layout.addWidget(QLabel("Annotations:"))
        self.ann_list = QListWidget()
        layout.addWidget(self.ann_list, stretch=1)

        return w

    def _build_timeline(self) -> QWidget:
        w = QWidget()
        w.setFixedHeight(44)
        layout = QHBoxLayout(w)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(6)

        prev_btn = QPushButton("<")
        prev_btn.setFixedWidth(28)
        prev_btn.clicked.connect(self._prev_frame)
        layout.addWidget(prev_btn)

        self.frame_slider = HorizontalSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.frame_slider, stretch=1)

        next_btn = QPushButton(">")
        next_btn.setFixedWidth(28)
        next_btn.clicked.connect(self._next_frame)
        layout.addWidget(next_btn)

        self.frame_spinbox = QSpinBox()
        self.frame_spinbox.setMinimum(0)
        self.frame_spinbox.setMaximum(0)
        self.frame_spinbox.setFixedWidth(70)
        self.frame_spinbox.editingFinished.connect(self._on_spinbox_changed)
        layout.addWidget(self.frame_spinbox)

        self.total_label = QLabel("/ 0")
        self.total_label.setFixedWidth(60)
        layout.addWidget(self.total_label)

        return w

    # ======================================================================
    # Signal connections
    # ======================================================================

    def _connect_signals(self) -> None:
        self.view.mouse_pressed.connect(self._on_mouse_press)
        self.view.mouse_released.connect(self._on_mouse_release)
        self.view.mouse_moved.connect(self._on_mouse_move)

    def _apply_shortcuts(self) -> None:
        shortcuts = [
            (QKeySequence(Qt.Key.Key_Left), self._prev_frame),
            (QKeySequence(Qt.Key.Key_Right), self._next_frame),
            (QKeySequence("A"), self._add_frame_to_stack),
            (QKeySequence("P"), self._sam2_propagate),
            (QKeySequence("C"), self._sam2_clear),
        ]
        for seq, slot in shortcuts:
            QShortcut(seq, self).activated.connect(slot)

    # ======================================================================
    # Video management
    # ======================================================================

    def _active_video(self) -> Optional[VideoSettings]:
        if self.state.active_video_index is None:
            return None
        if 0 <= self.state.active_video_index < len(self.state.open_videos):
            return self.state.open_videos[self.state.active_video_index]
        return None

    def _add_video(self, path: str) -> None:
        vs = VideoSettings(video_path=path)
        self.state.open_videos.append(vs)

    def _add_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Videos (*.mp4 *.avi *.mkv *.mov)"
        )
        if path:
            self._add_video(path)
            self._refresh_video_list()
            self._open_video(len(self.state.open_videos) - 1)

    def _refresh_video_list(self) -> None:
        self.video_list.clear()
        for vs in self.state.open_videos:
            item = QListWidgetItem(Path(vs.video_path).name)
            item.setData(Qt.ItemDataRole.UserRole, vs.video_path)
            self.video_list.addItem(item)

    def _on_video_selected(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        for idx, vs in enumerate(self.state.open_videos):
            if vs.video_path == path:
                self._open_video(idx)
                return

    def _open_video(self, idx: int) -> None:
        if idx == self.state.active_video_index:
            return

        vs = self.state.open_videos[idx]
        self._vm = VideoManager(vs.video_path)
        self.state.active_video_index = idx
        self._img_w = self._vm.width
        self._img_h = self._vm.height

        # Initialize SAM2 with new video if enabled
        if self.state.sam2_predictor is not None:
            try:
                self.state.sam2_predictor.init_video(Path(vs.video_path))
            except Exception as e:
                self.statusBar().showMessage(f"Failed to init SAM2 video: {e}", 3000)
                traceback.print_exc()

        # Build subsampled indices (all frames for now)
        self.state.subsampled_indices = list(range(self._vm.total_frames))
        self.state.current_frame_pos = 0

        # Update timeline
        self.frame_slider.setMaximum(len(self.state.subsampled_indices) - 1)
        self.frame_spinbox.setMaximum(len(self.state.subsampled_indices) - 1)
        self.total_label.setText(f"/ {len(self.state.subsampled_indices)}")

        # Refresh stack list
        self._refresh_stack_list()

        # Refresh annotations list
        self._refresh_annotations_list()

        # Decode first frame
        self._decode_current_frame()

    # ======================================================================
    # Frame navigation
    # ======================================================================

    def _current_frame_index(self) -> Optional[int]:
        if not self.state.subsampled_indices:
            return None
        if 0 <= self.state.current_frame_pos < len(self.state.subsampled_indices):
            return self.state.subsampled_indices[self.state.current_frame_pos]
        return None

    def _prev_frame(self) -> None:
        if self.state.current_frame_pos > 0:
            self.state.current_frame_pos -= 1
            self.frame_slider.setValue(self.state.current_frame_pos)
            self._decode_current_frame()

    def _next_frame(self) -> None:
        if self.state.current_frame_pos < len(self.state.subsampled_indices) - 1:
            self.state.current_frame_pos += 1
            self.frame_slider.setValue(self.state.current_frame_pos)
            self._decode_current_frame()

    def _on_slider_changed(self, value: int) -> None:
        if self.state.current_frame_pos != value:
            self.state.current_frame_pos = value
            self._decode_current_frame()

    def _on_spinbox_changed(self) -> None:
        value = self.frame_spinbox.value()

        # Validate the value is within bounds
        if value < 0 or value >= len(self.state.subsampled_indices):
            # Invalid value, revert to current position
            self.frame_spinbox.blockSignals(True)
            self.frame_spinbox.setValue(self.state.current_frame_pos)
            self.frame_spinbox.blockSignals(False)
            self.statusBar().showMessage(
                f"Invalid frame position. Valid range: 0-{len(self.state.subsampled_indices) - 1}",
                2000,
            )
            return

        # Valid value, navigate to it
        if self.state.current_frame_pos != value:
            self.state.current_frame_pos = value
            self.frame_slider.setValue(value)
            self._decode_current_frame()

    def _decode_current_frame(self) -> None:
        if self._vm is None:
            return

        fi = self._current_frame_index()
        if fi is None:
            return

        frame = self._vm.get_frame(fi)
        if frame is None:
            return

        # Apply crop ROI for visualization if configured (unless hidden)
        vs = self._active_video()
        if vs and vs.video_path in self.state.crop_rois and not self._roi_hidden:
            roi = self.state.crop_rois[vs.video_path]
            frame = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w].copy()

        self.canvas.set_image(frame)
        self._refresh_canvas()

        # Update spinbox
        self.frame_spinbox.blockSignals(True)
        self.frame_spinbox.setValue(self.state.current_frame_pos)
        self.frame_spinbox.blockSignals(False)

    # ======================================================================
    # Label stack
    # ======================================================================

    def _add_frame_to_stack(self) -> None:
        vs = self._active_video()
        if vs is None:
            return

        fi = self._current_frame_index()
        if fi is None:
            return

        stack = self.state.label_stack.setdefault(vs.video_path, [])
        if fi not in stack:
            stack.append(fi)
            self._refresh_stack_list()

            # If in "only label frames" mode, update subsampled indices
            if self.only_label_frames_cb.isChecked():
                self.state.subsampled_indices = sorted(stack)
                self.frame_slider.setMaximum(len(self.state.subsampled_indices) - 1)
                self.frame_spinbox.setMaximum(len(self.state.subsampled_indices) - 1)
                self.total_label.setText(f"/ {len(self.state.subsampled_indices)}")

            self.statusBar().showMessage(f"Added frame {fi} to label stack", 2000)

    def _refresh_stack_list(self) -> None:
        self.stack_list.clear()
        vs = self._active_video()
        if vs is None:
            return

        stack = sorted(self.state.label_stack.get(vs.video_path, []))
        for fi in stack:
            item = QListWidgetItem(self.stack_list)
            widget = FrameListItem(fi)
            widget.delete_clicked.connect(self._delete_from_label_stack)
            item.setSizeHint(widget.sizeHint())
            self.stack_list.addItem(item)
            self.stack_list.setItemWidget(item, widget)

    def _on_stack_item_clicked(self, item: QListWidgetItem) -> None:
        widget = self.stack_list.itemWidget(item)
        if widget is None:
            return
        fi = widget.frame_index

        # Find position in subsampled indices
        try:
            pos = self.state.subsampled_indices.index(fi)
            self.state.current_frame_pos = pos
            self.frame_slider.setValue(pos)
            self._decode_current_frame()
        except ValueError:
            # Frame not in current subsampled indices
            self.statusBar().showMessage(f"Frame {fi} not in current view mode", 2000)

    def _delete_from_label_stack(self, frame_index: int) -> None:
        """Remove a frame from the label stack."""
        vs = self._active_video()
        if vs is None:
            return

        stack = self.state.label_stack.get(vs.video_path, [])
        if frame_index in stack:
            stack.remove(frame_index)
            self._refresh_stack_list()
            self.statusBar().showMessage(f"Removed frame {frame_index} from label stack", 2000)

    def _on_label_frames_toggle(self, state: int) -> None:
        """Toggle between all frames and only label stack frames."""
        vs = self._active_video()
        if vs is None or self._vm is None:
            return

        if state == Qt.CheckState.Checked.value:
            # Show only label stack frames
            label_frames = sorted(self.state.label_stack.get(vs.video_path, []))
            if not label_frames:
                self.statusBar().showMessage("No frames in label stack", 2000)
                self.only_label_frames_cb.setChecked(False)
                return

            self.state.subsampled_indices = label_frames
        else:
            # Show all frames
            self.state.subsampled_indices = list(range(self._vm.total_frames))

        # Reset position to start
        self.state.current_frame_pos = 0

        # Update timeline
        self.frame_slider.setMaximum(len(self.state.subsampled_indices) - 1)
        self.frame_spinbox.setMaximum(len(self.state.subsampled_indices) - 1)
        self.total_label.setText(f"/ {len(self.state.subsampled_indices)}")

        # Refresh display
        self._decode_current_frame()

        mode = (
            "label frames only"
            if state == Qt.CheckState.Checked.value
            else "all frames"
        )
        self.statusBar().showMessage(f"Seeker mode: {mode}", 2000)

    def _on_auto_method_changed(self) -> None:
        """Update label when method changes."""
        method = self.auto_method_combo.currentText()
        if method == "Random":
            self.auto_param_label.setText("Count:")
            self.auto_param_spin.setToolTip("Number of random frames to add")
        else:  # Slice
            self.auto_param_label.setText("Interval:")
            self.auto_param_spin.setToolTip("Add every Nth frame")

    def _auto_add_frames(self) -> None:
        """Add frames automatically using selected method."""
        vs = self._active_video()
        if vs is None:
            self.statusBar().showMessage("No video selected", 2000)
            return

        if self._vm is None:
            return

        method = self.auto_method_combo.currentText()
        param = self.auto_param_spin.value()

        # Get existing frames to avoid duplicates
        existing = set(self.state.label_stack.get(vs.video_path, []))
        total_frames = self._vm.total_frames

        if method == "Random":
            # Random selection
            import random

            available = [i for i in range(total_frames) if i not in existing]
            if len(available) == 0:
                self.statusBar().showMessage("All frames already in stack", 2000)
                return

            count = min(param, len(available))
            new_frames = random.sample(available, count)

        else:  # Slice
            # Every Nth frame
            new_frames = [i for i in range(0, total_frames, param) if i not in existing]
            if len(new_frames) == 0:
                self.statusBar().showMessage("All frames already in stack", 2000)
                return

        # Add frames
        stack = self.state.label_stack.setdefault(vs.video_path, [])
        stack.extend(new_frames)
        self._refresh_stack_list()

        # If in "only label frames" mode, update subsampled indices
        if self.only_label_frames_cb.isChecked():
            self.state.subsampled_indices = sorted(stack)
            self.frame_slider.setMaximum(len(self.state.subsampled_indices) - 1)
            self.frame_spinbox.setMaximum(len(self.state.subsampled_indices) - 1)
            self.total_label.setText(f"/ {len(self.state.subsampled_indices)}")

        self.statusBar().showMessage(
            f"Added {len(new_frames)} frames using {method} method", 3000
        )

    # ======================================================================
    # Crop ROI selection
    # ======================================================================

    def _toggle_crop_mode(self) -> None:
        self._crop_mode = self._crop_btn.isChecked()
        if self._crop_mode:
            roi_w = self.roi_width_spin.value()
            roi_h = self.roi_height_spin.value()
            self.statusBar().showMessage(
                f"Crop ROI mode: Click to place {roi_w}×{roi_h} region", 0
            )
        else:
            self.statusBar().showMessage("Crop ROI mode disabled", 2000)
            self._clear_crop_preview()

    def _toggle_hide_roi(self) -> None:
        self._roi_hidden = self._hide_roi_btn.isChecked()
        self._decode_current_frame()
        status = "hidden (full frame)" if self._roi_hidden else "visible (cropped)"
        self.statusBar().showMessage(f"ROI visualization {status}", 2000)

    def _clear_roi(self) -> None:
        vs = self._active_video()
        if vs is None:
            return

        if vs.video_path in self.state.crop_rois:
            del self.state.crop_rois[vs.video_path]
            save_roi_json(self.state.crop_rois)
            self._decode_current_frame()
            self.statusBar().showMessage(f"Cleared ROI for {vs.video_path}", 3000)
        else:
            self.statusBar().showMessage("No ROI set for current video", 2000)

    # ======================================================================
    # Annotations
    # ======================================================================

    def _canvas_offset(self) -> tuple[float, float]:
        """Return (roi.x, roi.y) when a crop-ROI is active, else (0, 0)."""
        vs = self._active_video()
        if vs and vs.video_path in self.state.crop_rois and not self._roi_hidden:
            roi = self.state.crop_rois[vs.video_path]
            return float(roi.x), float(roi.y)
        return 0.0, 0.0

    def _canvas_to_fullframe(self, x: float, y: float) -> tuple[float, float]:
        ox, oy = self._canvas_offset()
        return x + ox, y + oy

    def _set_annotation_mode(self, mode: str) -> None:
        """Toggle into *mode* (``"point"`` or ``"polygon"``), or cancel if already active."""
        if self._annotation_mode == mode:
            self._cancel_annotation_mode()
            return
        self._annotation_mode = mode
        self._polygon_in_progress = []
        self.btn_pick_point.setChecked(mode == "point")
        self.btn_pick_polygon.setChecked(mode == "polygon")
        self.ann_polygon_hint.setVisible(mode == "polygon")
        hint = "Click canvas to place point" if mode == "point" else "Click to add vertices; right-click to finish"
        self.statusBar().showMessage(hint, 0)

    def _cancel_annotation_mode(self) -> None:
        self._annotation_mode = None
        self._polygon_in_progress = []
        self.btn_pick_point.setChecked(False)
        self.btn_pick_polygon.setChecked(False)
        self.ann_polygon_hint.setVisible(False)
        self.statusBar().showMessage("Annotation mode cancelled", 2000)
        self._refresh_canvas()

    def _finalize_polygon(self) -> None:
        if len(self._polygon_in_progress) < 3:
            self.statusBar().showMessage("Need at least 3 points for a polygon", 2000)
            return
        label = self.ann_label_edit.text().strip() or "annotation"
        self._store_annotation(label, "polygon", list(self._polygon_in_progress))
        self._polygon_in_progress = []
        self._annotation_mode = None
        self.btn_pick_polygon.setChecked(False)
        self.ann_polygon_hint.setVisible(False)
        self.statusBar().showMessage(f"Saved polygon annotation '{label}'", 3000)
        self._refresh_canvas()

    def _store_annotation(self, label: str, kind: str, pts: list[list[float]]) -> None:
        vs = self._active_video()
        if vs is None:
            return
        ann = Annotation(label=label, kind=kind, data=pts)
        self.state.annotations.setdefault(vs.video_path, []).append(ann)
        self._refresh_annotations_list()
        self._refresh_canvas()

    def _refresh_annotations_list(self) -> None:
        self.ann_list.clear()
        vs = self._active_video()
        if vs is None:
            return
        for i, ann in enumerate(self.state.annotations.get(vs.video_path, [])):
            label_text = f"[{ann.kind[0].upper()}] {ann.label}  ({len(ann.data)} pt{'s' if len(ann.data) != 1 else ''})"
            item = QListWidgetItem(self.ann_list)
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(4, 1, 4, 1)
            row_l.setSpacing(6)
            row_l.addWidget(QLabel(label_text), stretch=1)
            del_btn = QPushButton("🗑")
            del_btn.setFixedSize(24, 22)
            del_btn.setStyleSheet("QPushButton { font-size: 13px; padding: 0; }")
            del_btn.clicked.connect(lambda _=False, idx=i: self._delete_annotation(idx))
            row_l.addWidget(del_btn)
            item.setSizeHint(row_w.sizeHint())
            self.ann_list.addItem(item)
            self.ann_list.setItemWidget(item, row_w)

    def _delete_annotation(self, idx: int) -> None:
        vs = self._active_video()
        if vs is None:
            return
        anns = self.state.annotations.get(vs.video_path, [])
        if 0 <= idx < len(anns):
            removed = anns.pop(idx)
            self.statusBar().showMessage(f"Deleted annotation '{removed.label}'", 2000)
            self._refresh_annotations_list()
            self._refresh_canvas()

    # ======================================================================
    # Mouse handlers
    # ======================================================================

    def _on_mouse_press(
        self,
        x: float,
        y: float,
        button: Qt.MouseButton,
        modifiers: Qt.KeyboardModifiers,
    ) -> None:
        # ── Annotation picking ────────────────────────────────────────────
        if self._annotation_mode == "point" and button == Qt.MouseButton.LeftButton:
            label = self.ann_label_edit.text().strip() or "annotation"
            fx, fy = self._canvas_to_fullframe(x, y)
            self._store_annotation(label, "point", [[fx, fy]])
            self._annotation_mode = None
            self.btn_pick_point.setChecked(False)
            self.statusBar().showMessage(f"Saved point annotation '{label}'", 3000)
            return

        if self._annotation_mode == "polygon":
            if button == Qt.MouseButton.LeftButton:
                fx, fy = self._canvas_to_fullframe(x, y)
                self._polygon_in_progress.append([fx, fy])
                self._refresh_canvas()
                self.statusBar().showMessage(
                    f"Polygon: {len(self._polygon_in_progress)} vertices — right-click to finish", 0
                )
                return
            if button == Qt.MouseButton.RightButton:
                self._finalize_polygon()
                return

        if self._crop_mode:
            # Place ROI with configured dimensions
            roi_w = self.roi_width_spin.value()
            roi_h = self.roi_height_spin.value()

            # Center ROI at click position
            roi_x = int(x - roi_w / 2)
            roi_y = int(y - roi_h / 2)

            # Clamp to frame boundaries
            if self._vm:
                frame = self._vm.get_frame(self._current_frame_index())
                if frame is not None:
                    frame_h, frame_w = frame.shape[:2]
                    roi_x = max(0, min(roi_x, frame_w - roi_w))
                    roi_y = max(0, min(roi_y, frame_h - roi_h))

            vs = self._active_video()
            if vs:
                roi = CropROI(x=roi_x, y=roi_y, w=roi_w, h=roi_h)
                self.state.crop_rois[vs.video_path] = roi
                save_roi_json(self.state.crop_rois)
                self.statusBar().showMessage(
                    f"Crop ROI set: {roi_w}×{roi_h} at ({roi_x}, {roi_y})", 5000
                )

                # Refresh display
                self._decode_current_frame()

            self._crop_btn.setChecked(False)
            self._crop_mode = False
            self._clear_crop_preview()
            return

        # SAM2 point prompting
        if self.state.sam2_predictor is not None:
            vs = self._active_video()
            fi = self._current_frame_index()
            if vs and fi is not None:
                fs = self._get_sam2_frame_state()
                if fs is None:
                    return

                # Right click: delete nearby point
                if button == Qt.MouseButton.RightButton:
                    for pts_list in [fs.pos_points, fs.neg_points]:
                        for i, pt in enumerate(pts_list):
                            if _dist(x, y, pt[0], pt[1]) < 15:  # Larger radius for easier deletion
                                pts_list.pop(i)
                                self._sam2_predict()
                                self.statusBar().showMessage("Deleted point", 1000)
                                return
                    self.statusBar().showMessage("No point near click", 1000)
                    return

                # Left click: add new point
                if button == Qt.MouseButton.LeftButton:
                    is_negative = modifiers & Qt.KeyboardModifier.ControlModifier
                    if is_negative:
                        fs.neg_points.append((x, y))
                        self.statusBar().showMessage("Added negative point (red)", 2000)
                    else:
                        fs.pos_points.append((x, y))
                        self.statusBar().showMessage("Added positive point (green)", 2000)

                    # Auto-add this frame to label stack
                    label_stack = self.state.label_stack.setdefault(vs.video_path, [])
                    if fi not in label_stack:
                        label_stack.append(fi)
                        label_stack.sort()
                        self._refresh_stack_list()
                        self.statusBar().showMessage(f"Added frame {fi} to label stack", 2000)

                    self._sam2_predict()

    def _on_mouse_release(self, x: float, y: float, button: Qt.MouseButton) -> None:
        pass  # ROI placement now happens on press

    def _on_mouse_move(self, x: float, y: float) -> None:
        # Show crop preview if in crop mode
        if self._crop_mode:
            self._draw_crop_preview(x, y)

    def _draw_crop_preview(self, x: float, y: float) -> None:
        """Draw ROI rectangle preview centered at cursor."""
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QPen, QColor
        from PySide6.QtCore import Qt

        # Remove old preview
        self._clear_crop_preview()

        roi_w = self.roi_width_spin.value()
        roi_h = self.roi_height_spin.value()

        # Center ROI at cursor
        rect_x = x - roi_w / 2
        rect_y = y - roi_h / 2

        # Draw dashed yellow rectangle
        pen = QPen(QColor("#FFFF00"), 2.0)
        pen.setStyle(Qt.PenStyle.DashLine)
        self._crop_rect_item = self.canvas.addRect(
            QRectF(rect_x, rect_y, roi_w, roi_h), pen
        )
        self._crop_rect_item.setZValue(10.0)  # Draw on top

    def _clear_crop_preview(self) -> None:
        """Remove crop preview rectangle."""
        if self._crop_rect_item is not None:
            self.canvas.removeItem(self._crop_rect_item)
            self._crop_rect_item = None

    # ======================================================================
    # Canvas refresh
    # ======================================================================

    def _refresh_canvas(self) -> None:
        vs = self._active_video()
        fi = self._current_frame_index()
        if vs is None or fi is None:
            return

        # Get SAM2 frame state
        sam2_fs = self._get_sam2_frame_state()
        
        # Load mask from dataset if not in memory
        if sam2_fs and sam2_fs.current_mask is None and vs is not None:
            loaded_mask = self._load_mask_from_dataset(fi, vs.video_path)
            if loaded_mask is not None:
                sam2_fs.current_mask = loaded_mask

        self.canvas.refresh_annotations(
            sam2_frame_state=sam2_fs,
            show_sam_points=self.state.show_sam_points,
            show_sam_masks=self.state.show_sam_masks,
            sam_mask_alpha=self.state.sam_mask_alpha,
            annotations=self.state.annotations.get(vs.video_path, []),
            polygon_in_progress=self._polygon_in_progress or None,
            canvas_offset=self._canvas_offset(),
        )

    # ======================================================================
    # SAM2
    # ======================================================================

    def _get_sam2_frame_state(self) -> Optional[SAM2FrameState]:
        vs = self._active_video()
        fi = self._current_frame_index()
        if vs is None or fi is None:
            return None

        frame_states = self.state.sam2_frame_states.setdefault(vs.video_path, {})
        if fi not in frame_states:
            frame_states[fi] = SAM2FrameState()

        return frame_states[fi]

    def _get_dataset_root(self) -> Path:
        """Get root directory for dataset export."""
        return Path("labeled-data")

    @staticmethod
    def _make_frame_id(frame_idx: int, video_path: str) -> str:
        """Return a collision-safe frame ID: {idx:06d}_{sha256(video_path)[:8].hex()}."""
        digest = hashlib.sha256(video_path.encode()).digest()[:8].hex()
        return f"{frame_idx:06d}_{digest}"

    def _load_mask_from_dataset(self, frame_idx: int, video_path: str) -> Optional[np.ndarray]:
        """Load mask for a frame from the exported dataset.

        The mask on disk is cropped to the ROI (if one exists).  We embed it
        back into a full-frame zero canvas so that the canvas overlay is
        positioned correctly in scene (full-frame) coordinates.
        """
        dataset_root = self._get_dataset_root()
        seg_class_dir = dataset_root / "SegmentationClass"
        frame_id = self._make_frame_id(frame_idx, video_path)
        mask_path = seg_class_dir / f"{frame_id}.png"

        if not mask_path.exists():
            return None

        try:
            mask_rgb = np.array(Image.open(mask_path))
            mask_binary = np.any(mask_rgb > 0, axis=-1).astype(np.float32)

            # If a ROI was applied at export time the saved mask is cropped.
            # Expand it back to full-frame so canvas coordinates are correct.
            roi = self.state.crop_rois.get(video_path)
            if roi is not None and self._vm is not None:
                full_mask = np.zeros((self._vm.height, self._vm.width), dtype=np.float32)
                mh, mw = mask_binary.shape[:2]
                full_mask[roi.y : roi.y + mh, roi.x : roi.x + mw] = mask_binary
                return full_mask

            return mask_binary
        except Exception as e:
            print(f"Failed to load mask from {mask_path}: {e}")
            return None

    def _export_single_frame(self, frame_idx: int, mask: np.ndarray) -> bool:
        """Export a single frame and its mask to VOC format.
        
        Returns True if successful, False otherwise.
        """
        if self._vm is None:
            return False
        
        vs = self._active_video()
        if vs is None:
            return False
        
        try:
            dataset_root = self._get_dataset_root()
            jpeg_dir = dataset_root / "JPEGImages"
            seg_class_dir = dataset_root / "SegmentationClass"
            seg_obj_dir = dataset_root / "SegmentationObject"
            imageset_dir = dataset_root / "ImageSets" / "Segmentation"
            default_file = imageset_dir / "default.txt"

            for d in [jpeg_dir, seg_class_dir, seg_obj_dir, imageset_dir]:
                d.mkdir(parents=True, exist_ok=True)

            # Compute collision-safe frame ID
            frame_id = self._make_frame_id(frame_idx, vs.video_path)

            # Get raw frame
            frame = self._vm.get_frame(frame_idx)
            if frame is None:
                return False

            # Apply ROI crop if available for this video
            roi = self.state.crop_rois.get(vs.video_path)
            if roi is not None:
                x, y, w, h = roi.x, roi.y, roi.w, roi.h
                frame_h, frame_w = frame.shape[:2]
                x = max(0, min(x, frame_w - 1))
                y = max(0, min(y, frame_h - 1))
                w = min(w, frame_w - x)
                h = min(h, frame_h - y)
                frame = frame[y : y + h, x : x + w]

            # Save cropped frame
            jpeg_path = jpeg_dir / f"{frame_id}.jpg"
            cv2.imwrite(str(jpeg_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Build and crop mask
            TONGUE_COLOR = (250, 50, 83)
            if mask is not None:
                if roi is not None:
                    cropped_mask = mask[y : y + h, x : x + w]
                else:
                    cropped_mask = mask
                mask_rgb = np.zeros((cropped_mask.shape[0], cropped_mask.shape[1], 3), dtype=np.uint8)
                mask_binary = (cropped_mask > 0).astype(np.uint8)
                mask_rgb[mask_binary == 1] = TONGUE_COLOR
            else:
                mask_rgb = np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)

            # Save masks
            seg_class_path = seg_class_dir / f"{frame_id}.png"
            Image.fromarray(mask_rgb).save(seg_class_path)

            seg_obj_path = seg_obj_dir / f"{frame_id}.png"
            shutil.copy(seg_class_path, seg_obj_path)

            # Update default.txt
            existing_ids = set()
            if default_file.exists():
                with open(default_file, "r", encoding="utf-8") as f:
                    existing_ids = {line.strip() for line in f if line.strip()}

            existing_ids.add(frame_id)
            with open(default_file, "w", encoding="utf-8") as f:
                for fid in sorted(existing_ids):
                    f.write(f"{fid}\n")

            # Update export.json (frames + rois sections)
            export_path = dataset_root / "export.json"
            export_data: dict = {"frames": {}, "rois": {}, "annotations": {}}
            if export_path.exists():
                try:
                    export_data = json.loads(export_path.read_text(encoding="utf-8"))
                    export_data.setdefault("frames", {})
                    export_data.setdefault("rois", {})
                    export_data.setdefault("annotations", {})
                except Exception:
                    pass
            export_data["frames"][frame_id] = {
                "video": vs.video_path,
                "frame_index": frame_idx,
            }
            if roi is not None:
                export_data["rois"][vs.video_path] = roi.model_dump()
            tmp = export_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(export_data, indent=2), encoding="utf-8")
            os.replace(tmp, export_path)

            return True
            
        except Exception as e:
            print(f"Failed to export frame {frame_idx}: {e}")
            traceback.print_exc()
            return False

    def _toggle_sam2(self) -> None:
        if self.state.sam2_predictor is not None:
            # Disable SAM2
            self.state.sam2_predictor = None
            self.btn_sam2.setText("Enable SAM2")
            self.statusBar().showMessage("SAM2 disabled", 2000)
        else:
            # Show non-cancellable progress dialog while model loads
            dlg = QProgressDialog("Loading SAM2 model…", None, 0, 0, self)
            dlg.setWindowTitle("Please wait")
            dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
            dlg.setCancelButton(None)
            dlg.setMinimumDuration(0)
            dlg.show()
            QApplication.processEvents()
            self._sam2_loading_dialog = dlg

            vs = self._active_video()
            video_path = vs.video_path if vs is not None else None

            def _load():
                from ..sam2_model import SAM2Predictor

                pred = SAM2Predictor(model_size="small")
                if video_path is not None:
                    pred.init_video(Path(video_path))
                return pred

            self._sam2_worker = _Worker(_load)
            self._sam2_worker.finished.connect(self._on_sam2_loaded)
            self._sam2_worker.error.connect(self._on_sam2_load_error)
            self._sam2_worker.start()
            # Disable button while loading
            self.btn_sam2.setEnabled(False)

    def _on_sam2_loaded(self, pred) -> None:
        if self._sam2_loading_dialog is not None:
            self._sam2_loading_dialog.close()
            self._sam2_loading_dialog = None
        self.state.sam2_predictor = pred
        self.btn_sam2.setText("Disable SAM2")
        self.btn_sam2.setEnabled(True)
        self.statusBar().showMessage("SAM2 ready", 3000)

    def _on_sam2_load_error(self, err: str) -> None:
        if self._sam2_loading_dialog is not None:
            self._sam2_loading_dialog.close()
            self._sam2_loading_dialog = None
        self.btn_sam2.setEnabled(True)
        QMessageBox.warning(self, "SAM2 Error", f"Failed to load SAM2:\n{err}")
        traceback.print_exc()

    def _sam2_toggle_draw_box(self) -> None:
        self.state.sam2_draw_box_mode = self.btn_sam2_draw_box.isChecked()

    def _sam2_predict(self) -> None:
        if self.state.sam2_predictor is None:
            return

        vs = self._active_video()
        fi = self._current_frame_index()
        if vs is None or fi is None or self._vm is None:
            return

        fs = self._get_sam2_frame_state()
        if fs is None:
            return

        # Run SAM2 prediction
        try:
            # Convert prompts to numpy arrays if needed
            box = np.array(fs.box) if fs.box is not None else None
            pos_points = np.array(fs.pos_points) if fs.pos_points else None
            neg_points = np.array(fs.neg_points) if fs.neg_points else None

            mask = self.state.sam2_predictor.predict_frame(
                fi,
                box=box,
                pos_points=pos_points,
                neg_points=neg_points,
            )
            fs.current_mask = mask
            
            # Immediately export to dataset
            if self._export_single_frame(fi, mask):
                self.statusBar().showMessage(f"Saved mask for frame {fi}", 1000)
            
            self._refresh_canvas()
        except Exception as e:
            self.statusBar().showMessage(f"SAM2 prediction failed: {e}", 5000)
            traceback.print_exc()

    def _sam2_clear(self) -> None:
        fs = self._get_sam2_frame_state()
        if fs:
            fs.box = None
            fs.pos_points = []
            fs.neg_points = []
            fs.current_mask = None
            self._refresh_canvas()

    def _sam2_clear_propagated(self) -> None:
        vs = self._active_video()
        if vs:
            frame_states = self.state.sam2_frame_states.get(vs.video_path, {})
            for fs in frame_states.values():
                fs.current_mask = None
            self._refresh_sam2_prop_list()

    def _sam2_add_propagated_to_labeled(self) -> None:
        """Add all propagated frames to the label stack and clear propagation."""
        vs = self._active_video()
        if vs is None:
            return

        frame_states = self.state.sam2_frame_states.get(vs.video_path, {})
        propagated_frames = [
            fi for fi, fs in frame_states.items() if fs.current_mask is not None
        ]

        if not propagated_frames:
            self.statusBar().showMessage("No propagated frames to add", 2000)
            return

        # Add to label stack
        stack = self.state.label_stack.setdefault(vs.video_path, [])
        new_frames = [fi for fi in propagated_frames if fi not in stack]
        stack.extend(new_frames)

        # Clear propagated frames
        for fi in propagated_frames:
            frame_states[fi].current_mask = None

        # Refresh UI
        self._refresh_stack_list()
        self._refresh_sam2_prop_list()

        # Update subsampled indices if in "only label frames" mode
        if self.only_label_frames_cb.isChecked():
            self.state.subsampled_indices = sorted(stack)
            self.frame_slider.setMaximum(len(self.state.subsampled_indices) - 1)
            self.frame_spinbox.setMaximum(len(self.state.subsampled_indices) - 1)
            self.total_label.setText(f"/ {len(self.state.subsampled_indices)}")

        self.statusBar().showMessage(
            f"Added {len(new_frames)} propagated frames to label stack", 3000
        )

    def _sam2_propagate(self) -> None:
        if self.state.sam2_predictor is None:
            QMessageBox.warning(self, "SAM2", "SAM2 not enabled")
            return

        vs = self._active_video()
        fi = self._current_frame_index()
        if vs is None or fi is None or self._vm is None:
            return

        fs = self._get_sam2_frame_state()
        if fs is None or not fs.pos_points:
            QMessageBox.warning(self, "SAM2", "Add at least one positive point first")
            return

        max_frames = self.sam2_max_frames_spin.value()
        quality_thresh = self.sam2_quality_spin.value()

        progress = QProgressDialog("Propagating SAM2...", "Cancel", 0, max_frames, self)
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.show()
        QApplication.processEvents()

        try:
            # Propagate forward from current frame
            frame_states = self.state.sam2_frame_states.setdefault(vs.video_path, {})

            for i in range(max_frames):
                if progress.wasCanceled():
                    break

                next_fi = fi + i + 1
                if next_fi >= self._vm.total_frames:
                    break

                progress.setValue(i)
                progress.setLabelText(f"Propagating to frame {next_fi}...")
                QApplication.processEvents()

                # Propagate using previous mask
                prev_mask = (
                    frame_states[fi + i].current_mask
                    if (fi + i) in frame_states
                    else None
                )
                if prev_mask is None:
                    break

                # For first prediction, use seed frame prompts
                # For subsequent frames, propagate without prompts (mask-only)
                if i == 0:
                    box = np.array(fs.box) if fs.box is not None else None
                    pos_points = np.array(fs.pos_points) if fs.pos_points else None
                    neg_points = np.array(fs.neg_points) if fs.neg_points else None
                else:
                    box = None
                    pos_points = None
                    neg_points = None

                mask = self.state.sam2_predictor.predict_frame(
                    next_fi, box=box, pos_points=pos_points, neg_points=neg_points
                )

                # Store mask only (no prompts for propagated frames)
                if next_fi not in frame_states:
                    frame_states[next_fi] = SAM2FrameState()
                frame_states[next_fi].current_mask = mask
                
                # Export to dataset immediately
                self._export_single_frame(next_fi, mask)

            progress.close()
            self._refresh_sam2_prop_list()
            self.statusBar().showMessage(f"Propagated {i + 1} frames", 5000)

        except Exception as e:
            progress.close()
            QMessageBox.warning(self, "SAM2 Propagation Error", str(e))
            traceback.print_exc()

    def _sam2_refresh_all_predictions(self) -> None:
        """Re-run SAM2 inference on all label-stack frames that have stored prompts.

        Useful for regenerating the dataset after mask files have been deleted,
        as long as the prompts are still in the workspace.
        """
        if self.state.sam2_predictor is None:
            QMessageBox.warning(self, "SAM2", "Enable SAM2 first.")
            return

        vs = self._active_video()
        if vs is None or self._vm is None:
            return

        stack = sorted(self.state.label_stack.get(vs.video_path, []))
        if not stack:
            QMessageBox.information(self, "SAM2", "Label stack is empty.")
            return

        # Collect frames that have at least one prompt
        frame_states = self.state.sam2_frame_states.get(vs.video_path, {})
        frames_with_prompts = [
            fi for fi in stack
            if fi in frame_states and (
                frame_states[fi].pos_points
                or frame_states[fi].neg_points
                or frame_states[fi].box is not None
            )
        ]

        if not frames_with_prompts:
            QMessageBox.information(
                self,
                "SAM2",
                "No label-stack frames have stored SAM2 prompts.",
            )
            return

        progress = QProgressDialog(
            f"Refreshing {len(frames_with_prompts)} predictions...",
            "Cancel",
            0,
            len(frames_with_prompts),
            self,
        )
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.show()
        QApplication.processEvents()

        exported_count = 0
        try:
            for i, fi in enumerate(frames_with_prompts):
                if progress.wasCanceled():
                    break

                progress.setValue(i)
                progress.setLabelText(f"Frame {fi} ({i + 1}/{len(frames_with_prompts)})...")
                QApplication.processEvents()

                fs = frame_states[fi]
                box = np.array(fs.box) if fs.box is not None else None
                pos_points = np.array(fs.pos_points) if fs.pos_points else None
                neg_points = np.array(fs.neg_points) if fs.neg_points else None

                try:
                    mask = self.state.sam2_predictor.predict_frame(
                        fi,
                        box=box,
                        pos_points=pos_points,
                        neg_points=neg_points,
                    )
                    fs.current_mask = mask
                    if self._export_single_frame(fi, mask):
                        exported_count += 1
                except Exception as e:
                    print(f"Failed prediction for frame {fi}: {e}")

        finally:
            progress.close()

        # Refresh canvas if the current frame was in the batch
        fi_now = self._current_frame_index()
        if fi_now in frames_with_prompts:
            self._refresh_canvas()

        self.statusBar().showMessage(
            f"Refreshed {exported_count}/{len(frames_with_prompts)} predictions", 5000
        )

    def _refresh_sam2_prop_list(self) -> None:
        self.sam2_prop_list.clear()
        vs = self._active_video()
        if vs is None:
            return

        frame_states = self.state.sam2_frame_states.get(vs.video_path, {})
        for fi in sorted(frame_states.keys()):
            if frame_states[fi].current_mask is not None:
                item = QListWidgetItem(self.sam2_prop_list)
                widget = FrameListItem(fi)
                widget.delete_clicked.connect(self._delete_from_sam2_frames)
                item.setSizeHint(widget.sizeHint())
                self.sam2_prop_list.addItem(item)
                self.sam2_prop_list.setItemWidget(item, widget)

    def _delete_from_sam2_frames(self, frame_index: int) -> None:
        """Remove a frame from SAM2 propagated frames."""
        vs = self._active_video()
        if vs is None:
            return

        frame_states = self.state.sam2_frame_states.get(vs.video_path, {})
        if frame_index in frame_states:
            del frame_states[frame_index]
            self._refresh_sam2_prop_list()
            # Also refresh canvas if we're currently viewing this frame
            if self._current_frame_index() == frame_index:
                self._refresh_canvas()
            self.statusBar().showMessage(f"Removed SAM2 frame {frame_index}", 2000)

    def _on_sam_show_points_toggled(self, checked: bool) -> None:
        self.state.show_sam_points = checked
        self._refresh_canvas()

    def _on_sam_show_masks_toggled(self, checked: bool) -> None:
        self.state.show_sam_masks = checked
        self._refresh_canvas()

    def _on_sam_alpha_changed(self, value: int) -> None:
        self.state.sam_mask_alpha = value / 100.0
        self.sam_alpha_label.setText(f"{value}%")
        self._refresh_canvas()

    # ======================================================================
    # Export
    # ======================================================================

    def _export_dataset(self) -> None:
        """Export all label-stack frames to VOC format.
        
        Note: Frames are also auto-exported when SAM2 masks are created.
        This function is useful for batch exports or re-exports.
        """
        vs = self._active_video()
        if vs is None or self._vm is None:
            return

        stack = sorted(self.state.label_stack.get(vs.video_path, []))
        if not stack:
            QMessageBox.information(self, "Export", "No frames in label stack.")
            return

        progress = QProgressDialog(
            f"Exporting {len(stack)} frames...", "Cancel", 0, len(stack), self
        )
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.show()
        QApplication.processEvents()

        try:
            frame_states = self.state.sam2_frame_states.get(vs.video_path, {})
            exported_count = 0

            for i, fi in enumerate(stack):
                if progress.wasCanceled():
                    return

                progress.setValue(i)
                progress.setLabelText(f"Exporting frame {fi}...")
                QApplication.processEvents()

                # Get or load mask
                mask = None
                if fi in frame_states:
                    fs = frame_states[fi]
                    if fs.current_mask is not None:
                        mask = fs.current_mask
                    else:
                        # Try loading from dataset
                        mask = self._load_mask_from_dataset(fi, vs.video_path)
                        if mask is not None:
                            fs.current_mask = mask

                # Export using helper function
                if self._export_single_frame(fi, mask):
                    exported_count += 1

            progress.close()

            # Count total frames in dataset
            dataset_root = self._get_dataset_root()
            default_file = dataset_root / "ImageSets" / "Segmentation" / "default.txt"
            total_count = 0
            if default_file.exists():
                with open(default_file, "r", encoding="utf-8") as f:
                    total_count = sum(1 for line in f if line.strip())

            # Merge annotations + rois into export.json
            export_path = dataset_root / "export.json"
            export_data: dict = {"frames": {}, "rois": {}, "annotations": {}}
            if export_path.exists():
                try:
                    export_data = json.loads(export_path.read_text(encoding="utf-8"))
                    export_data.setdefault("frames", {})
                    export_data.setdefault("rois", {})
                    export_data.setdefault("annotations", {})
                except Exception:
                    pass

            if self.state.annotations:
                for vp, anns in self.state.annotations.items():
                    if anns:
                        export_data["annotations"][vp] = [a.model_dump() for a in anns]
            if self.state.crop_rois:
                for vp, roi in self.state.crop_rois.items():
                    export_data["rois"][vp] = roi.model_dump()

            tmp = export_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(export_data, indent=2), encoding="utf-8")
            os.replace(tmp, export_path)

            ann_count = sum(len(v) for v in self.state.annotations.values())
            roi_count = len(self.state.crop_rois)

            self.statusBar().showMessage(
                f"Exported {exported_count} frames to {dataset_root}/", 5000
            )
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported dataset to: {dataset_root}/\n\n"
                f"- Processed: {exported_count} frames\n"
                f"- Total frames in dataset: {total_count}\n"
                f"- Annotations exported: {ann_count}\n"
                f"- ROIs exported: {roi_count}",
            )

        except Exception as e:
            progress.close()
            QMessageBox.warning(self, "Export Error", str(e))
            traceback.print_exc()

    # ======================================================================
    # Workspace persistence
    # ======================================================================

    def _get_workspace_path(self) -> Path:
        return Path("tt-label-workspace.json")

    def _save_workspace(self) -> None:
        try:
            workspace_path = self._get_workspace_path()

            data = {
                "version": "1.3",
                "videos": [vs.video_path for vs in self.state.open_videos],
                "active_video_index": self.state.active_video_index,
                "label_stack": self.state.label_stack,
                "sam2_prompts": {},
                "annotations": {
                    vp: [a.model_dump() for a in anns]
                    for vp, anns in self.state.annotations.items()
                    if anns
                },
            }

            # Save only prompts (masks are in dataset)
            for video_path, frame_states in self.state.sam2_frame_states.items():
                data["sam2_prompts"][video_path] = {}
                for frame_idx, fs in frame_states.items():
                    data["sam2_prompts"][video_path][str(frame_idx)] = {
                        "box": fs.box,
                        "pos_points": fs.pos_points,
                        "neg_points": fs.neg_points,
                    }

            tmp_path = workspace_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp_path, workspace_path)

            print(f"Saved workspace to {workspace_path}")

        except Exception as e:
            print(f"Failed to save workspace: {e}")
            traceback.print_exc()

    def _load_workspace(self) -> None:
        try:
            workspace_path = self._get_workspace_path()
            if not workspace_path.exists():
                return

            data = json.loads(workspace_path.read_text(encoding="utf-8"))

            # Load videos (avoid duplicates)
            existing_paths = {vs.video_path for vs in self.state.open_videos}
            for video_path in data.get("videos", []):
                if Path(video_path).exists() and video_path not in existing_paths:
                    self._add_video(video_path)

            self._refresh_video_list()

            # Restore label stack
            self.state.label_stack = data.get("label_stack", {})

            # Restore SAM2 prompts (masks will be loaded from dataset on demand)
            for video_path, prompts in data.get("sam2_prompts", {}).items():
                frame_states = {}
                for frame_idx_str, prompt_dict in prompts.items():
                    fs = SAM2FrameState(
                        box=prompt_dict.get("box"),
                        pos_points=prompt_dict.get("pos_points", []),
                        neg_points=prompt_dict.get("neg_points", []),
                    )
                    # Don't load masks - they'll be loaded from dataset on demand
                    frame_states[int(frame_idx_str)] = fs
                self.state.sam2_frame_states[video_path] = frame_states

            # Restore annotations
            for video_path, ann_list in data.get("annotations", {}).items():
                self.state.annotations[video_path] = [
                    Annotation(**a) for a in ann_list
                ]

            # Restore active video
            active_idx = data.get("active_video_index")
            if active_idx is not None and 0 <= active_idx < len(self.state.open_videos):
                self._open_video(active_idx)

            self.statusBar().showMessage(
                f"Loaded workspace: {len(self.state.open_videos)} videos", 3000
            )

        except Exception as e:
            print(f"Failed to load workspace: {e}")
            traceback.print_exc()

    def closeEvent(self, event) -> None:
        self._save_workspace()
        save_roi_json(self.state.crop_rois)
        if self._vm:
            self._vm.release()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
