"""tt-label: Simplified SAM2-only annotation tool."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

from PySide6.QtCore import Qt, QThread, QTimer, Signal

from PySide6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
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

from .app_model import AppModel
from .canvas import AnnotationCanvas
from .curation import DisplayInfo, FrameCurator
from .dataset import DatasetStore
from .models import CropROI, CurationStatus
from .session import VideoSession
from .tools import (
    AnnotationPointTool,
    AnnotationPolygonTool,
    PlaceROITool,
    SAM2BoxTool,
    SAM2PointTool,
    Tool,
    build_clamped_roi,
)
from .worker import BatchWorker, PropagateJob


class FrameListItem(QWidget):
    """Custom widget for list items with a delete button."""

    delete_clicked = Signal(int)  # emits frame index

    def __init__(self, frame_index: int, parent=None):
        super().__init__(parent)
        self.frame_index = frame_index

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(8)

        label = QLabel(f"Frame {frame_index + 1}")
        layout.addWidget(label, stretch=1)

        delete_btn = QPushButton("X")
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

    mouse_pressed = Signal(float, float, Qt.MouseButton, Qt.KeyboardModifier)
    mouse_released = Signal(float, float, Qt.MouseButton)
    mouse_moved = Signal(float, float)

    def __init__(self, scene: AnnotationCanvas, parent=None) -> None:
        super().__init__(scene, parent)
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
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
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        step = 10 if ctrl else self.singleStep()
        if event.key() == Qt.Key.Key_Left:
            self.setValue(self.value() - step)
            event.accept()
        elif event.key() == Qt.Key.Key_Right:
            self.setValue(self.value() + step)
            event.accept()
        elif event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            event.ignore()
        else:
            super().keyPressEvent(event)


class MainWindow(QMainWindow):
    """Simplified SAM2-only annotation tool."""

    def __init__(self, workspace: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Tongue Tracking — Label")
        self._workspace_path = workspace

        # Domain model
        self.model = AppModel()

        # Active mouse tool (Strategy pattern)
        self._active_tool: Tool | None = None
        self._roi_preview: CropROI | None = None

        # SAM2 loading worker / dialog (kept alive during async load)
        self._sam2_worker: Optional[_Worker] = None
        self._sam2_loading_dialog = None

        # Track currently displayed frame for deferred save
        self._last_displayed_fi: Optional[int] = None
        self._dirty_fi: Optional[int] = None  # frame needing save
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(500)
        self._save_timer.timeout.connect(self._flush_dirty_frame)

        # Slider scrub debounce — only decode after user stops dragging
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(100)
        self._scrub_timer.timeout.connect(self._on_scrub_settle)

        # Dataset store
        self.dataset = DatasetStore()
        self.dataset.frame_removed.connect(self._on_dataset_frame_removed)

        # Frame curation (created on session switch)
        self._curator: FrameCurator | None = None

        # Currently bound session (for disconnect)
        self._bound_session: Optional[VideoSession] = None

        # Batch worker state
        self._batch_worker: Optional[BatchWorker] = None
        self._batch_progress: Optional[QProgressDialog] = None

        # UI
        self._build_ui()
        self._connect_signals()
        self._apply_shortcuts()

        # Load workspace
        ws_kwargs: dict = dict(
            labeled_frames_fn=lambda vp: set(self.dataset.labeled_frames(vp)),
        )
        if self._workspace_path is not None:
            ws_kwargs["path"] = self._workspace_path
        self.model.load_workspace(**ws_kwargs)
        # Ensure export.json metadata reflects restored workspace state.
        self._sync_export_metadata()
        self._refresh_video_list()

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
        # --- ROI placement ---
        crop_btn = QPushButton("Place ROI")
        crop_btn.setCheckable(True)
        crop_btn.setToolTip("Click canvas to place crop ROI center")
        crop_btn.clicked.connect(self._toggle_place_roi_mode)
        self.toolbar.addWidget(crop_btn)
        self._crop_btn = crop_btn

        # --- ROI X offset spinbox ---
        self.toolbar.addWidget(QLabel(" X:"))
        self._roi_x_spin = QSpinBox()
        self._roi_x_spin.setRange(0, 9999)
        self._roi_x_spin.setFixedWidth(90)
        self._roi_x_spin.setToolTip("ROI X offset (top-left corner)")
        self._roi_x_spin.valueChanged.connect(self._on_roi_xy_changed)
        self.toolbar.addWidget(self._roi_x_spin)

        # --- ROI Y offset spinbox ---
        self.toolbar.addWidget(QLabel(" Y:"))
        self._roi_y_spin = QSpinBox()
        self._roi_y_spin.setRange(0, 9999)
        self._roi_y_spin.setFixedWidth(90)
        self._roi_y_spin.setToolTip("ROI Y offset (top-left corner)")
        self._roi_y_spin.valueChanged.connect(self._on_roi_xy_changed)
        self.toolbar.addWidget(self._roi_y_spin)

        # --- ROI width spinbox ---
        self.toolbar.addWidget(QLabel(" W:"))
        self._roi_w_spin = QSpinBox()
        self._roi_w_spin.setRange(64, 9999)
        self._roi_w_spin.setValue(512)
        self._roi_w_spin.setSingleStep(32)
        self._roi_w_spin.setFixedWidth(90)
        self._roi_w_spin.setToolTip("ROI width (must be a multiple of 32)")
        self._roi_w_spin.valueChanged.connect(self._on_roi_w_changed)
        self.toolbar.addWidget(self._roi_w_spin)

        # --- ROI height spinbox ---
        self.toolbar.addWidget(QLabel(" H:"))
        self._roi_h_spin = QSpinBox()
        self._roi_h_spin.setRange(64, 9999)
        self._roi_h_spin.setValue(384)
        self._roi_h_spin.setSingleStep(32)
        self._roi_h_spin.setFixedWidth(90)
        self._roi_h_spin.setToolTip("ROI height (must be a multiple of 32)")
        self._roi_h_spin.valueChanged.connect(self._on_roi_h_changed)
        self.toolbar.addWidget(self._roi_h_spin)

        clear_roi_btn = QPushButton("Clear ROI")
        clear_roi_btn.setToolTip("Remove ROI for current video")
        clear_roi_btn.clicked.connect(self._clear_roi)
        self.toolbar.addWidget(clear_roi_btn)

        self.toolbar.addSeparator()

        self._hide_roi_btn = QCheckBox("ROI")
        self._hide_roi_btn.setChecked(True)
        self._hide_roi_btn.setToolTip("Toggle ROI visualization")
        self._hide_roi_btn.toggled.connect(
            lambda checked: self.model.set_roi_hidden(not checked)
        )
        self.toolbar.addWidget(self._hide_roi_btn)

        self.ann_show_cb = QCheckBox("Annotations")
        self.ann_show_cb.setChecked(True)
        self.ann_show_cb.toggled.connect(self.model.set_show_annotations)
        self.toolbar.addWidget(self.ann_show_cb)

        self.sam2_show_points_cb = QCheckBox("Points")
        self.sam2_show_points_cb.setChecked(True)
        self.sam2_show_points_cb.toggled.connect(self._on_sam_show_points_toggled)
        self.toolbar.addWidget(self.sam2_show_points_cb)

        self.sam2_show_masks_cb = QCheckBox("Masks")
        self.sam2_show_masks_cb.setChecked(True)
        self.sam2_show_masks_cb.toggled.connect(self._on_sam_show_masks_toggled)
        self.toolbar.addWidget(self.sam2_show_masks_cb)

        self.toolbar.addWidget(QLabel(" Alpha:"))
        self.sam_alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.sam_alpha_slider.setRange(0, 100)
        self.sam_alpha_slider.setValue(40)
        self.sam_alpha_slider.setFixedWidth(80)
        self.sam_alpha_slider.valueChanged.connect(self._on_sam_alpha_changed)
        self.toolbar.addWidget(self.sam_alpha_slider)
        self.sam_alpha_label = QLabel("40%")
        self.toolbar.addWidget(self.sam_alpha_label)

        # --- Help ---
        self.toolbar.addSeparator()
        help_btn = QPushButton("?")
        help_btn.setFixedWidth(28)
        help_btn.setToolTip("Show keyboard shortcuts")
        help_btn.clicked.connect(self._show_help)
        self.toolbar.addWidget(help_btn)

    def _show_help(self) -> None:
        text = (
            "<h3>Keyboard Shortcuts</h3>"
            "<table cellpadding='4'>"
            "<tr><td><b>Left / A</b></td><td>Previous frame</td></tr>"
            "<tr><td><b>Right / D</b></td><td>Next frame</td></tr>"
            "<tr><td><b>Ctrl+Left</b></td><td>Back 10 frames</td></tr>"
            "<tr><td><b>Ctrl+Right</b></td><td>Forward 10 frames</td></tr>"
            "<tr><td><b>F</b></td><td>Select / deselect current frame</td></tr>"
            "<tr><td><b>V</b></td><td>Toggle annotation visibility</td></tr>"
            "<tr><td><b>Esc</b></td><td>Cancel current tool</td></tr>"
            "<tr><td><b>Ctrl+Z</b></td><td>Undo</td></tr>"
            "<tr><td><b>Ctrl+Shift+Z</b></td><td>Redo</td></tr>"
            "<tr><td colspan='2'><hr></td></tr>"
            "<tr><td colspan='2'><b>SAM2</b></td></tr>"
            "<tr><td><b>Click</b></td><td>Positive point</td></tr>"
            "<tr><td><b>Right-click</b></td><td>Negative point</td></tr>"
            "<tr><td><b>Ctrl+Click / Middle-click</b></td><td>Remove nearest point</td></tr>"
            "<tr><td><b>P</b></td><td>Propagate</td></tr>"
            "<tr><td><b>C</b></td><td>Clear prompts / mask</td></tr>"
            "<tr><td colspan='2'><hr></td></tr>"
            "<tr><td colspan='2'><b>Review Mode</b></td></tr>"
            "<tr><td><b>Y</b></td><td>Accept frame (next pending)</td></tr>"
            "<tr><td><b>N</b></td><td>Reject frame (next pending)</td></tr>"
            "<tr><td colspan='2'><hr></td></tr>"
            "<tr><td><b>Scroll wheel</b></td><td>Zoom canvas</td></tr>"
            "</table>"
        )
        QMessageBox.information(self, "Keyboard Shortcuts", text)

    def _build_left_panel(self) -> QWidget:
        w = QWidget()
        w.setMinimumWidth(180)
        w.setMaximumWidth(280)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        layout.addWidget(QLabel("Videos"))
        self.video_list = QListWidget()
        self.video_list.itemClicked.connect(self._on_video_selected)
        layout.addWidget(self.video_list)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add Video...")
        add_btn.clicked.connect(self._add_video_dialog)
        btn_row.addWidget(add_btn)
        remove_btn = QPushButton("Remove")
        remove_btn.setToolTip("Remove selected video from session")
        remove_btn.clicked.connect(self._remove_video)
        btn_row.addWidget(remove_btn)
        layout.addLayout(btn_row)

        return w

    def _build_center_panel(self) -> QWidget:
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
        w = QWidget()
        w.setMinimumWidth(280)
        w.setMaximumWidth(440)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget, stretch=1)

        selected_tab = self._build_selected_tab()
        self.tab_widget.addTab(selected_tab, "Selected Frames")

        sam2_tab = self._build_sam2_tab()
        self.tab_widget.addTab(sam2_tab, "SAM2")

        ann_tab = self._build_annotations_tab()
        self.tab_widget.addTab(ann_tab, "Annotations")

        review_tab = self._build_review_tab()
        self.tab_widget.addTab(review_tab, "Review")

        return w

    def _build_selected_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Select Frame [F]")
        add_btn.clicked.connect(self._select_current_frame)
        btn_row.addWidget(add_btn)
        layout.addLayout(btn_row)

        self.only_selected_frames_cb = QCheckBox("Seek Only Selected Frames")
        self.only_selected_frames_cb.setToolTip(
            "Toggle between all frames and only selected frames frames"
        )
        self.only_selected_frames_cb.stateChanged.connect(
            self._on_selected_frames_toggle
        )
        layout.addWidget(self.only_selected_frames_cb)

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
        self.stack_list.currentItemChanged.connect(self._on_stack_item_selected)
        layout.addWidget(self.stack_list)

        return w

    def _build_sam2_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.sam2_model_combo = QComboBox()
        model_sizes = self._available_sam2_model_sizes()
        self.sam2_model_combo.addItems(model_sizes)
        default_model = "small" if "small" in model_sizes else model_sizes[0]
        self.sam2_model_combo.setCurrentText(default_model)
        self.sam2_model_combo.setToolTip(
            "SAM2 checkpoint to load from Hugging Face/local cache"
        )
        model_row.addWidget(self.sam2_model_combo)
        layout.addLayout(model_row)

        self.btn_sam2 = QPushButton("Enable SAM2")
        self.btn_sam2.setCheckable(True)
        self.btn_sam2.clicked.connect(self._toggle_sam2)
        layout.addWidget(self.btn_sam2)

        hint = QLabel(
            "Click: positive point\nCtrl+click: negative point\nRight-click: remove point"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.btn_sam2_draw_box = QPushButton("Draw Box")
        self.btn_sam2_draw_box.setCheckable(True)
        self.btn_sam2_draw_box.clicked.connect(self._sam2_toggle_draw_box)
        layout.addWidget(self.btn_sam2_draw_box)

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

        btn = QPushButton("Propagate [P]")
        btn.clicked.connect(self._sam2_propagate)
        layout.addWidget(btn)
        btn = QPushButton("Clear Prompts [C]")
        btn.clicked.connect(self._sam2_clear)
        layout.addWidget(btn)
        btn = QPushButton("Clear Propagated")
        btn.clicked.connect(self._sam2_clear_propagated)
        layout.addWidget(btn)
        btn = QPushButton("Accept Propagated")
        btn.setToolTip(
            "Export propagated masks to dataset and add frames to selected frames"
        )
        btn.clicked.connect(self._sam2_add_propagated_to_labeled)
        layout.addWidget(btn)
        layout.addWidget(QLabel("Propagated frames:"))
        self.only_propagated_cb = QCheckBox("Only Propagated")
        self.only_propagated_cb.setToolTip(
            "Navigate only propagated frames — use Y/N/C to curate"
        )
        self.only_propagated_cb.stateChanged.connect(self._on_only_propagated_toggled)
        layout.addWidget(self.only_propagated_cb)
        self.sam2_prop_list = QListWidget()
        self.sam2_prop_list.currentItemChanged.connect(self._on_prop_item_selected)
        layout.addWidget(self.sam2_prop_list)

        return w

    def _available_sam2_model_sizes(self) -> list[str]:
        """Return available SAM2 model sizes, with a safe fallback."""
        fallback = ["tiny", "small", "base-plus", "large"]
        try:
            from ..sam2_model import MODEL_CONFIGS

            model_sizes = list(MODEL_CONFIGS.keys())
            return model_sizes or fallback
        except Exception:
            return fallback

    def _build_annotations_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        lbl_row = QHBoxLayout()
        lbl_row.addWidget(QLabel("Label:"))
        self.ann_label_edit = QLineEdit()
        self.ann_label_edit.setPlaceholderText("e.g. spout, eye …")
        lbl_row.addWidget(self.ann_label_edit)
        layout.addLayout(lbl_row)

        pick_row = QHBoxLayout()
        self.btn_pick_point = QPushButton("Pick Point")
        self.btn_pick_point.setCheckable(True)
        self.btn_pick_point.clicked.connect(lambda: self._set_annotation_mode("point"))
        pick_row.addWidget(self.btn_pick_point)

        self.btn_pick_polygon = QPushButton("Pick Polygon")
        self.btn_pick_polygon.setCheckable(True)
        self.btn_pick_polygon.clicked.connect(
            lambda: self._set_annotation_mode("polygon")
        )
        pick_row.addWidget(self.btn_pick_polygon)
        layout.addLayout(pick_row)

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

    def _build_review_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        btn_import = QPushButton("Import Predictions...")
        btn_import.clicked.connect(self._import_predictions_dialog)
        layout.addWidget(btn_import)

        btn_clear = QPushButton("Clear Predictions")
        btn_clear.setToolTip("Remove imported predictions and exit review mode")
        btn_clear.clicked.connect(self._clear_predictions)
        layout.addWidget(btn_clear)

        # Filter
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter:"))
        self.review_filter_combo = QComboBox()
        self.review_filter_combo.addItems(["Pending", "Flagged", "All"])
        self.review_filter_combo.currentTextChanged.connect(
            self._on_review_filter_changed
        )
        filter_row.addWidget(self.review_filter_combo)
        layout.addLayout(filter_row)

        # Frame info
        info_group = QGroupBox("Frame Info")
        info_layout = QVBoxLayout(info_group)
        info_layout.setContentsMargins(4, 4, 4, 4)
        self.review_id_label = QLabel("ID: —")
        info_layout.addWidget(self.review_id_label)
        self.review_origin_label = QLabel("Origin: —")
        info_layout.addWidget(self.review_origin_label)
        self.review_flags_label = QLabel("Flags: none")
        info_layout.addWidget(self.review_flags_label)
        self.review_stats_label = QLabel("Area: —  Conf: —")
        info_layout.addWidget(self.review_stats_label)
        self.review_status_label = QLabel("Status: —")
        info_layout.addWidget(self.review_status_label)
        layout.addWidget(info_group)

        # Accept / Reject
        btn_row = QHBoxLayout()
        btn_accept = QPushButton("Accept [Y]")
        btn_accept.clicked.connect(self._review_accept)
        btn_row.addWidget(btn_accept)
        btn_reject = QPushButton("Reject [N]")
        btn_reject.clicked.connect(self._review_reject)
        btn_row.addWidget(btn_reject)
        layout.addLayout(btn_row)

        # Redo With SAM / Clear Mask
        sam_row = QHBoxLayout()
        btn_redo_sam = QPushButton("Redo With SAM")
        btn_redo_sam.setToolTip(
            "Replace the reviewed mask with the current SAM2 result and mark accepted"
        )
        btn_redo_sam.clicked.connect(self._review_redo_with_sam)
        sam_row.addWidget(btn_redo_sam)
        btn_clear_mask = QPushButton("Clear Mask")
        btn_clear_mask.setToolTip(
            "Save an empty mask to the reviewed dataset and mark accepted"
        )
        btn_clear_mask.clicked.connect(self._review_clear_mask)
        sam_row.addWidget(btn_clear_mask)
        layout.addLayout(sam_row)

        # Progress
        self.review_progress_label = QLabel("Progress: — / —")
        layout.addWidget(self.review_progress_label)

        btn_accept_unflagged = QPushButton("Accept All Unflagged")
        btn_accept_unflagged.clicked.connect(self._review_accept_all_unflagged)
        layout.addWidget(btn_accept_unflagged)

        btn_reject_pending = QPushButton("Reject Remaining")
        btn_reject_pending.clicked.connect(self._review_reject_remaining)
        layout.addWidget(btn_reject_pending)

        # Flagged navigation
        flag_row = QHBoxLayout()
        btn_prev_flag = QPushButton("< Prev Flagged")
        btn_prev_flag.clicked.connect(self._review_prev_flagged)
        flag_row.addWidget(btn_prev_flag)
        btn_next_flag = QPushButton("Next Flagged >")
        btn_next_flag.clicked.connect(self._review_next_flagged)
        flag_row.addWidget(btn_next_flag)
        layout.addLayout(flag_row)

        # Review mode toggle
        self.review_mode_cb = QCheckBox("Review Mode")
        self.review_mode_cb.setToolTip("Toggle between review and normal navigation")
        self.review_mode_cb.stateChanged.connect(self._on_review_mode_toggled)
        layout.addWidget(self.review_mode_cb)

        # Merge reviewed data into canonical dataset
        btn_merge = QPushButton("Merge Dataset")
        btn_merge.setToolTip(
            "Copy all accepted reviewed frames into the canonical labeled dataset"
        )
        btn_merge.clicked.connect(self._merge_dataset)
        layout.addWidget(btn_merge)

        layout.addStretch()
        return w

    def _build_timeline(self) -> QWidget:
        w = QWidget()
        w.setMinimumHeight(44)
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
        self.frame_spinbox.setMinimum(1)
        self.frame_spinbox.setMaximum(1)
        self.frame_spinbox.setFixedWidth(80)
        self.frame_spinbox.editingFinished.connect(self._on_spinbox_changed)
        layout.addWidget(self.frame_spinbox)

        self.total_label = QLabel("/ 0")
        self.total_label.setMinimumWidth(70)
        layout.addWidget(self.total_label)

        self.frame_number_label = QLabel("F: —")
        self.frame_number_label.setToolTip("Video frame number (absolute)")
        self.frame_number_label.setMinimumWidth(80)
        layout.addWidget(self.frame_number_label)

        return w

    # ======================================================================
    # Signal connections
    # ======================================================================

    def _connect_signals(self) -> None:
        self.view.mouse_pressed.connect(self._on_mouse_press)
        self.view.mouse_released.connect(self._on_mouse_release)
        self.view.mouse_moved.connect(self._on_mouse_move)

        # Model signals
        self.model.session_added.connect(lambda _: self._refresh_video_list())
        self.model.session_removed.connect(lambda _: self._refresh_video_list())
        self.model.active_session_changed.connect(self._on_session_changed)
        self.model.viz_changed.connect(self._refresh_canvas)

    def _apply_shortcuts(self) -> None:
        shortcuts = [
            (QKeySequence(Qt.Key.Key_Left), self._prev_frame),
            (QKeySequence(Qt.Key.Key_Right), self._next_frame),
            (QKeySequence("Ctrl+Left"), lambda: self._step_frames(-10)),
            (QKeySequence("Ctrl+Right"), lambda: self._step_frames(10)),
            (QKeySequence("A"), self._prev_frame),
            (QKeySequence("D"), self._next_frame),
            (QKeySequence("F"), self._select_current_frame),
            (QKeySequence("P"), self._sam2_propagate),
            (QKeySequence("C"), self._sam2_clear),
            (QKeySequence("V"), self._toggle_annotations),
            (QKeySequence(Qt.Key.Key_Escape), self.restore_default_tool),
            (QKeySequence("Ctrl+Z"), self._undo),
            (QKeySequence("Ctrl+Shift+Z"), self._redo),
            (QKeySequence("Y"), self._review_accept),
            (QKeySequence("N"), self._review_reject),
        ]
        for seq, slot in shortcuts:
            QShortcut(seq, self).activated.connect(slot)

    # ======================================================================
    # Session binding
    # ======================================================================

    def _bind_session(self, session: VideoSession) -> None:
        session.frame_changed.connect(self._on_frame_changed)
        session.frame_decoded.connect(self._on_frame_decoded)
        session.nav_indices_changed.connect(self._on_nav_indices_changed)
        session.selected_frames_changed.connect(self._refresh_selected_list)
        session.crop_roi_changed.connect(self._on_crop_roi_changed)
        session.annotations_changed.connect(self._refresh_annotations_list)
        session.annotations_changed.connect(self._sync_export_metadata)
        session.sam2_frame_updated.connect(self._on_sam2_frame_updated)
        session.curation_changed.connect(self._update_review_info)
        self._bound_session = session

    def _unbind_session(self, session: VideoSession) -> None:
        session.frame_changed.disconnect(self._on_frame_changed)
        session.frame_decoded.disconnect(self._on_frame_decoded)
        session.nav_indices_changed.disconnect(self._on_nav_indices_changed)
        session.selected_frames_changed.disconnect(self._refresh_selected_list)
        session.crop_roi_changed.disconnect(self._on_crop_roi_changed)
        session.annotations_changed.disconnect(self._refresh_annotations_list)
        session.annotations_changed.disconnect(self._sync_export_metadata)
        session.sam2_frame_updated.disconnect(self._on_sam2_frame_updated)
        session.curation_changed.disconnect(self._update_review_info)
        self._bound_session = None

    # ======================================================================
    # Session signal reaction slots
    # ======================================================================

    def _on_session_changed(self, session: VideoSession | None) -> None:
        """Handle active session switch."""
        # Unbind old session
        if self._bound_session is not None:
            self._save_prompted_frame()
            self._unbind_session(self._bound_session)

        if session is None:
            self._curator = None
            return

        self._curator = FrameCurator(session, self.dataset, parent=self)
        self._curator.curated.connect(self._on_curated)
        self._bind_session(session)

        # Initialize SAM2 with new video if enabled
        if self.model.sam2_predictor is not None:
            try:
                self.model.sam2_predictor.init_video(Path(session.video_path))
            except Exception as e:
                self.statusBar().showMessage(f"Failed to init SAM2 video: {e}", 3000)
                traceback.print_exc()

        # Update timeline
        self._on_nav_indices_changed(len(session.subsampled_indices))

        # Refresh panels
        self._refresh_selected_list()
        self._refresh_annotations_list()
        self._update_review_info()

        # Reset propagated-only filter
        self.only_propagated_cb.blockSignals(True)
        self.only_propagated_cb.setChecked(False)
        self.only_propagated_cb.blockSignals(False)

        # Auto-switch to Review tab if session has predictions in review mode
        if session.review_mode:
            for i in range(self.tab_widget.count()):
                if self.tab_widget.tabText(i) == "Review":
                    self.tab_widget.setCurrentIndex(i)
                    break
            self.review_mode_cb.blockSignals(True)
            self.review_mode_cb.setChecked(True)
            self.review_mode_cb.blockSignals(False)

        # Update ROI spinbox ranges for this video's frame size
        self._roi_x_spin.setMaximum(session.vm.width)
        self._roi_y_spin.setMaximum(session.vm.height)
        self._roi_w_spin.setMaximum(session.vm.width)
        self._roi_h_spin.setMaximum(session.vm.height)
        if session.crop_roi is not None:
            roi = session.crop_roi
            self._roi_x_spin.blockSignals(True)
            self._roi_y_spin.blockSignals(True)
            self._roi_w_spin.blockSignals(True)
            self._roi_h_spin.blockSignals(True)
            self._roi_x_spin.setValue(roi.x)
            self._roi_y_spin.setValue(roi.y)
            self._roi_w_spin.setValue(roi.w)
            self._roi_h_spin.setValue(roi.h)
            self._roi_x_spin.blockSignals(False)
            self._roi_y_spin.blockSignals(False)
            self._roi_w_spin.blockSignals(False)
            self._roi_h_spin.blockSignals(False)

        # Decode first frame
        self._decode_current_frame()

    def _on_nav_indices_changed(self, count: int) -> None:
        """Single place that updates slider max, spinbox max, total label.

        The slider is 0-based (position index); the spinbox is 1-based
        (user-facing) with conversion in the change handlers.

        Block signals while setting maximums so that Qt's automatic value
        clamping doesn't trigger _on_slider_changed with a wrong position
        (e.g. when switching from a larger to a smaller frame list).
        """
        self.frame_slider.blockSignals(True)
        self.frame_slider.setMaximum(max(0, count - 1))
        self.frame_slider.blockSignals(False)

        self.frame_spinbox.blockSignals(True)
        self.frame_spinbox.setMaximum(max(1, count))
        self.frame_spinbox.blockSignals(False)

        self.total_label.setText(f"/ {count}")

    def _on_frame_changed(self, fi: int) -> None:
        """React to the session's frame changing."""
        session = self.model.active_session
        if session is None:
            return

        # Sync slider (0-based position) and spinbox (1-based for display)
        pos = session.current_frame_pos
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(pos)
        self.frame_slider.blockSignals(False)

        self.frame_spinbox.blockSignals(True)
        self.frame_spinbox.setValue(pos + 1)
        self.frame_spinbox.blockSignals(False)

        self.frame_number_label.setText(f"F: {fi + 1}")

        self._update_review_info()

        # Skip decode if the scrub timer is running — it will decode
        # once the user stops dragging the slider.
        if not self._scrub_timer.isActive():
            self._decode_current_frame()

    def _on_crop_roi_changed(self, roi: CropROI | None) -> None:
        """Persist ROIs and refresh canvas when a crop ROI changes."""
        self.model.save_rois()
        self._sync_export_metadata()
        if roi is not None:
            self._roi_x_spin.blockSignals(True)
            self._roi_y_spin.blockSignals(True)
            self._roi_w_spin.blockSignals(True)
            self._roi_h_spin.blockSignals(True)
            self._roi_x_spin.setValue(roi.x)
            self._roi_y_spin.setValue(roi.y)
            self._roi_w_spin.setValue(roi.w)
            self._roi_h_spin.setValue(roi.h)
            self._roi_x_spin.blockSignals(False)
            self._roi_y_spin.blockSignals(False)
            self._roi_w_spin.blockSignals(False)
            self._roi_h_spin.blockSignals(False)
        self._refresh_canvas()

    def _on_sam2_frame_updated(self, fi: int) -> None:
        """Refresh canvas when any SAM2 frame state changes."""
        session = self.model.active_session
        if session is not None and session.current_frame_index == fi:
            self._refresh_canvas()

    # ======================================================================
    # Video management
    # ======================================================================

    def _add_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Videos (*.mp4 *.avi *.mkv *.mov)"
        )
        if not path:
            return
        session = self.model.add_session(path)
        if session is None:
            self.statusBar().showMessage(
                f"Video already loaded: {Path(path).name}", 3000
            )
            return
        self.model.set_active_session(len(self.model.sessions) - 1)

    def _remove_video(self) -> None:
        idx = self.model.active_index
        if idx is None:
            self.statusBar().showMessage("No video selected", 2000)
            return
        name = Path(self.model.sessions[idx].video_path).name
        self.model.remove_session(idx)
        self.statusBar().showMessage(f"Removed {name}", 3000)

    def _refresh_video_list(self) -> None:
        self.video_list.clear()
        for s in self.model.sessions:
            name = Path(s.video_path).name
            if s.has_predictions:
                name += " [Review]"
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, s.video_path)
            self.video_list.addItem(item)

    def _on_video_selected(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        for idx, s in enumerate(self.model.sessions):
            if s.video_path == path:
                self.model.set_active_session(idx)
                return

    # ======================================================================
    # Frame navigation
    # ======================================================================

    def _auto_mark_review_edited(self) -> bool:
        """Auto-accept the current review frame if it has SAM2 edits.

        Called before navigation so that edited frames are saved and
        removed from the pending list.  Returns True if a frame was
        accepted (and removed from the nav list).
        """
        if self._curator is None:
            return False
        session = self.model.active_session
        if session is None:
            return False
        fi = session.current_frame_index
        if fi is None:
            return False
        if self._curator.auto_accept_if_edited(fi):
            self._update_review_info()
            return True
        return False

    def _step_frames(self, delta: int) -> None:
        """Move *delta* positions forward (positive) or backward (negative)."""
        session = self.model.active_session
        if session is None:
            return
        self._auto_mark_review_edited()
        self._mark_dirty()
        new_pos = max(
            0,
            min(len(session.subsampled_indices) - 1, session.current_frame_pos + delta),
        )
        if new_pos != session.current_frame_pos:
            session.navigate_to_pos(new_pos)

    def _prev_frame(self) -> None:
        session = self.model.active_session
        if session is not None:
            self._auto_mark_review_edited()
            self._mark_dirty()
            session.prev_frame()

    def _next_frame(self) -> None:
        session = self.model.active_session
        if session is not None:
            removed = self._auto_mark_review_edited()
            self._mark_dirty()
            if removed:
                # The current frame was removed; position now points to the
                # next pending frame.  Just display it instead of skipping it.
                fi = session.current_frame_index
                if fi is not None:
                    session.frame_changed.emit(fi)
            else:
                session.next_frame()

    def _on_slider_changed(self, value: int) -> None:
        session = self.model.active_session
        if session is None or session.current_frame_pos == value:
            return
        self._mark_dirty()
        # Debounce: during rapid scrubbing only update the session position
        # (lightweight) and defer the expensive decode until the user pauses.
        session.navigate_to_pos(value)
        self._scrub_timer.start()

    def _on_scrub_settle(self) -> None:
        """Called after the slider stops moving — decode and display the frame."""
        self._decode_current_frame()

    def _on_spinbox_changed(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        # Spinbox is 1-based; convert to 0-based position
        pos = self.frame_spinbox.value() - 1
        if pos < 0 or pos >= len(session.subsampled_indices):
            self.frame_spinbox.blockSignals(True)
            self.frame_spinbox.setValue(session.current_frame_pos + 1)
            self.frame_spinbox.blockSignals(False)
            self.statusBar().showMessage(
                f"Invalid frame position. Valid range: 1-{len(session.subsampled_indices)}",
                2000,
            )
            return
        if session.current_frame_pos != pos:
            self._mark_dirty()
            session.navigate_to_pos(pos)

    # ------------------------------------------------------------------
    # Deferred frame saving
    # ------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        """Record that the currently displayed frame may need saving."""
        # Flush any pending dirty frame before recording a new one,
        # so rapid navigation doesn't lose intermediate edits.
        if self._dirty_fi is not None:
            self._save_timer.stop()
            self._do_save_frame(self._dirty_fi)
            self._dirty_fi = None
        if self._last_displayed_fi is not None:
            self._dirty_fi = self._last_displayed_fi
            self._save_timer.start()

    def _flush_dirty_frame(self) -> None:
        """Write the dirty frame to disk (timer callback)."""
        fi = self._dirty_fi
        self._dirty_fi = None
        if fi is None:
            return
        self._do_save_frame(fi)

    def _save_prompted_frame(self, fi: int | None = None) -> None:
        """Immediately export a frame to dataset.

        Used at close, session switch, and explicit list-item clicks.
        """
        self._save_timer.stop()
        self._dirty_fi = None
        if fi is None:
            fi = self._last_displayed_fi
        if fi is None:
            return

        # In review mode, auto-accept frames with SAM2 edits
        if self._curator is not None and self._curator.auto_accept_if_edited(fi):
            self._update_review_info()
            self._update_selected_border()
            return

        self._do_save_frame(fi)

    def _do_save_frame(self, fi: int) -> None:
        """Save a user-prompted frame to the dataset.

        Normal mode only — review saves go through FrameCurator.
        Only saves frames with user prompts (skips propagated-only).
        """
        session = self.model.active_session
        if session is None:
            return
        if session.review_mode:
            return  # review saves go through FrameCurator
        fs = session.sam2_frame_states.get(fi)
        if fs is None or fs.current_mask is None:
            return
        if not fs.has_user_prompts:
            return
        frame = session.vm.get_frame(fi)
        if frame is None:
            return
        roi = session.crop_roi

        # Auto-add to selected frames when saving to dataset
        session.select_frame(fi)
        self.dataset.save_frame(fi, session.video_path, frame, fs.current_mask, roi)

        # Mask is now persisted — clean up SAM2 state so revisiting
        # shows the dataset mask (red) instead of a stale SAM2 overlay.
        session.sam2_frame_states.pop(fi, None)
        self._remove_from_prop_list(fi)

    def _decode_current_frame(self) -> None:
        session = self.model.active_session
        if session is None:
            return

        fi = session.current_frame_index
        if fi is None:
            return

        session.request_frame(fi)

    def _on_frame_decoded(self, fi: int, frame: NDArray) -> None:
        """Slot for async frame decode — update the canvas if still relevant."""
        session = self.model.active_session
        if session is None or session.current_frame_index != fi:
            return

        self.canvas.set_image(frame)
        self._refresh_canvas()
        self._last_displayed_fi = fi

    # ======================================================================
    # Label stack
    # ======================================================================

    def _select_current_frame(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return
        if session.select_frame(fi):
            self.statusBar().showMessage(
                f"Added frame {fi + 1} to selected frames", 2000
            )

    def _refresh_selected_list(self) -> None:
        self.stack_list.blockSignals(True)
        self.stack_list.clear()
        session = self.model.active_session
        if session is not None:
            for fi in sorted(session.selected_frames):
                item = QListWidgetItem(self.stack_list)
                widget = FrameListItem(fi)
                widget.delete_clicked.connect(self._deselect_frame)
                item.setSizeHint(widget.sizeHint())
                self.stack_list.addItem(item)
                self.stack_list.setItemWidget(item, widget)
        self.stack_list.blockSignals(False)

        self._update_selected_border()

    def _on_stack_item_selected(
        self, current: QListWidgetItem | None, previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            return
        widget = self.stack_list.itemWidget(current)
        if not isinstance(widget, FrameListItem):
            return
        session = self.model.active_session
        if session is None:
            return
        fi = widget.frame_index
        self._save_prompted_frame()
        if not session.navigate_to_frame(fi):
            self.statusBar().showMessage(
                f"Frame {fi + 1} not in current view mode", 2000
            )

    def _deselect_frame(self, frame_index: int) -> None:
        session = self.model.active_session
        if session is None:
            return
        # Remove from list widget directly to preserve scroll position,
        # then update session with signal blocked to avoid a full rebuild.
        next_fi = None
        for i in range(self.stack_list.count()):
            item = self.stack_list.item(i)
            widget = self.stack_list.itemWidget(item)
            if isinstance(widget, FrameListItem) and widget.frame_index == frame_index:
                self.stack_list.blockSignals(True)
                self.stack_list.takeItem(i)
                # Pick the item now at the same index (next), or last item
                row = min(i, self.stack_list.count() - 1)
                if row >= 0:
                    nxt = self.stack_list.item(row)
                    nw = self.stack_list.itemWidget(nxt)
                    if isinstance(nw, FrameListItem):
                        next_fi = nw.frame_index
                    self.stack_list.setCurrentRow(row)
                self.stack_list.blockSignals(False)
                break
        session.selected_frames_changed.disconnect(self._refresh_selected_list)
        session.deselect_frame(frame_index)
        session.selected_frames_changed.connect(self._refresh_selected_list)
        # Navigate to the next highlighted item
        if next_fi is not None:
            session.navigate_to_frame(next_fi)
        self.statusBar().showMessage(
            f"Removed frame {frame_index + 1} from selected frames", 2000
        )

    def _on_selected_frames_toggle(self, state: int) -> None:
        session = self.model.active_session
        if session is None:
            return

        enabled = state == Qt.CheckState.Checked.value
        if not session.set_only_selected_frames(enabled):
            self.statusBar().showMessage("No frames in selected frames", 2000)
            self.only_selected_frames_cb.setChecked(False)
            return

        mode = "label frames only" if enabled else "all frames"
        self.statusBar().showMessage(f"Seeker mode: {mode}", 2000)

    def _on_auto_method_changed(self) -> None:
        method = self.auto_method_combo.currentText()
        if method == "Random":
            self.auto_param_label.setText("Count:")
            self.auto_param_spin.setToolTip("Number of random frames to add")
        else:
            self.auto_param_label.setText("Interval:")
            self.auto_param_spin.setToolTip("Add every Nth frame")

    def _auto_add_frames(self) -> None:
        session = self.model.active_session
        if session is None:
            self.statusBar().showMessage("No video selected", 2000)
            return

        method = self.auto_method_combo.currentText()
        param = self.auto_param_spin.value()
        added = session.auto_add_frames(method, param)
        if added == 0:
            self.statusBar().showMessage("All frames already in stack", 2000)
        else:
            self.statusBar().showMessage(
                f"Added {added} frames using {method} method", 3000
            )

    # ======================================================================
    # Crop ROI selection
    # ======================================================================

    def _toggle_place_roi_mode(self) -> None:
        if self._crop_btn.isChecked():
            if self._active_tool:
                self._active_tool.deactivate()
            roi_w = self._roi_w_spin.value()
            roi_h = self._roi_h_spin.value()
            self._active_tool = PlaceROITool(self, roi_w, roi_h)
            self._active_tool.activate()
            self.btn_pick_point.setChecked(False)
            self.btn_pick_polygon.setChecked(False)
            self.ann_polygon_hint.setVisible(False)
        else:
            self.restore_default_tool()

    def _on_roi_xy_changed(self) -> None:
        session = self.model.active_session
        if session is None or session.crop_roi is None:
            return
        x = self._roi_x_spin.value()
        y = self._roi_y_spin.value()
        old = session.crop_roi
        roi = build_clamped_roi(
            session.vm.width,
            session.vm.height,
            x + old.w // 2,
            y + old.h // 2,
            old.w,
            old.h,
        )
        session.set_crop_roi(roi)

    def _on_roi_w_changed(self) -> None:
        w = self._roi_w_spin.value()
        snapped = max(64, round(w / 32) * 32)
        if snapped != w:
            self._roi_w_spin.blockSignals(True)
            self._roi_w_spin.setValue(snapped)
            self._roi_w_spin.blockSignals(False)
        self._update_existing_roi_dimensions()

    def _on_roi_h_changed(self) -> None:
        h = self._roi_h_spin.value()
        snapped = max(64, round(h / 32) * 32)
        if snapped != h:
            self._roi_h_spin.blockSignals(True)
            self._roi_h_spin.setValue(snapped)
            self._roi_h_spin.blockSignals(False)
        self._update_existing_roi_dimensions()

    def _update_existing_roi_dimensions(self) -> None:
        """Resize existing ROI keeping same center, clamped to frame."""
        session = self.model.active_session
        if session is None or session.crop_roi is None:
            return
        old = session.crop_roi
        cx = old.x + old.w // 2
        cy = old.y + old.h // 2
        roi = build_clamped_roi(
            session.vm.width,
            session.vm.height,
            cx,
            cy,
            self._roi_w_spin.value(),
            self._roi_h_spin.value(),
        )
        session.set_crop_roi(roi)

    def _toggle_hide_roi(self) -> None:
        self._hide_roi_btn.setChecked(not self._hide_roi_btn.isChecked())

    def _clear_roi(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        if session.crop_roi is not None:
            session.clear_crop_roi()
            self.statusBar().showMessage(f"Cleared ROI for {session.video_path}", 3000)
        else:
            self.statusBar().showMessage("No ROI set for current video", 2000)

    # ======================================================================
    # Annotations
    # ======================================================================

    def _set_annotation_mode(self, mode: str) -> None:
        if (mode == "point" and isinstance(self._active_tool, AnnotationPointTool)) or (
            mode == "polygon" and isinstance(self._active_tool, AnnotationPolygonTool)
        ):
            self.restore_default_tool()
            return

        if self._active_tool:
            self._active_tool.deactivate()

        if mode == "point":
            self._active_tool = AnnotationPointTool(self)
        elif mode == "polygon":
            self._active_tool = AnnotationPolygonTool(self)

        if self._active_tool:
            self._active_tool.activate()

        self._crop_btn.setChecked(False)
        self.btn_pick_point.setChecked(mode == "point")
        self.btn_pick_polygon.setChecked(mode == "polygon")
        self.ann_polygon_hint.setVisible(mode == "polygon")

    def _cancel_annotation_mode(self) -> None:
        self.restore_default_tool()

    def _toggle_annotations(self) -> None:
        new_val = not self.model.viz.show_annotations
        self.model.set_show_annotations(new_val)
        self.ann_show_cb.setChecked(new_val)

    def _refresh_annotations_list(self) -> None:
        self.ann_list.clear()
        session = self.model.active_session
        if session is None:
            return
        for i, ann in enumerate(session.annotations):
            label_text = f"[{ann.kind[0].upper()}] {ann.label}  ({len(ann.data)} pt{'s' if len(ann.data) != 1 else ''})"
            item = QListWidgetItem(self.ann_list)
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(4, 1, 4, 1)
            row_l.setSpacing(6)
            row_l.addWidget(QLabel(label_text), stretch=1)
            del_btn = QPushButton("X")
            del_btn.setFixedSize(24, 22)
            del_btn.setStyleSheet("QPushButton { font-size: 13px; padding: 0; }")
            del_btn.clicked.connect(lambda _=False, idx=i: self._delete_annotation(idx))
            row_l.addWidget(del_btn)
            item.setSizeHint(row_w.sizeHint())
            self.ann_list.addItem(item)
            self.ann_list.setItemWidget(item, row_w)

    def _delete_annotation(self, idx: int) -> None:
        session = self.model.active_session
        if session is None:
            return
        removed = session.remove_annotation(idx)
        if removed is not None:
            self.statusBar().showMessage(f"Deleted annotation '{removed.label}'", 2000)
            self._refresh_canvas()

    # ======================================================================
    # ToolContext implementation
    # ======================================================================

    @property
    def session(self) -> Optional[VideoSession]:
        return self.model.active_session

    def view_scale(self) -> float:
        """Return current view zoom scale (scene-pixels per screen-pixel)."""
        return self.view.transform().m11()

    def request_sam2_predict(self) -> None:
        self._sam2_predict()

    def refresh_canvas(self) -> None:
        self._refresh_canvas()

    def set_roi_preview(self, roi: CropROI | None) -> None:
        self._roi_preview = roi
        self._refresh_canvas()

    def status(self, msg: str, timeout: int = 2000) -> None:
        self.statusBar().showMessage(msg, timeout)

    def ann_label_text(self) -> str:
        return self.ann_label_edit.text().strip() or "annotation"

    def restore_default_tool(self) -> None:
        if self._active_tool:
            self._active_tool.deactivate()
        if self.model.sam2_predictor is not None:
            if self.model.viz.sam2_draw_box_mode:
                self._active_tool = SAM2BoxTool(self)
            else:
                self._active_tool = SAM2PointTool(self)
        else:
            self._active_tool = None
        self._crop_btn.setChecked(False)
        self.btn_pick_point.setChecked(False)
        self.btn_pick_polygon.setChecked(False)
        self.ann_polygon_hint.setVisible(False)

    # ======================================================================
    # Dataset signal handlers
    # ======================================================================

    def _on_dataset_frame_removed(self, frame_idx: int, video_path: str) -> None:
        self._refresh_sam2_prop_list()
        session = self.model.active_session
        if session is not None and session.current_frame_index == frame_idx:
            self._refresh_canvas()

    def _sync_export_metadata(self) -> None:
        """Write current ROI + annotation metadata into labeled-data/export.json."""
        try:
            self.dataset.update_metadata(
                rois=self.model.collect_rois(),
                annotations=self.model.collect_annotations(),
            )
        except Exception:
            traceback.print_exc()

    # ======================================================================
    # Mouse handlers
    # ======================================================================

    def _in_frame(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside the frame pixmap area."""
        return self.canvas.sceneRect().contains(x, y)

    def _on_mouse_press(
        self,
        x: float,
        y: float,
        button: Qt.MouseButton,
        modifiers: Qt.KeyboardModifier,
    ) -> None:
        if self._active_tool and self._in_frame(x, y):
            self._active_tool.on_press(x, y, button, modifiers)

    def _on_mouse_release(self, x: float, y: float, button: Qt.MouseButton) -> None:
        if self._active_tool and self._in_frame(x, y):
            self._active_tool.on_release(x, y, button)

    def _on_mouse_move(self, x: float, y: float) -> None:
        if self._active_tool and self._in_frame(x, y):
            self._active_tool.on_move(x, y)

    # ======================================================================
    # Canvas refresh
    # ======================================================================

    _CONTEXT_COLORS = {
        "label": QColor(255, 0, 0),  # red — accepted / user-owned
        "prediction": QColor(0, 120, 255),  # blue — proposed / unreviewed
    }

    def _refresh_canvas(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return

        sam2_fs = session.get_or_create_frame_state(fi)

        # Resolve mask display via curator
        if self._curator is not None:
            di = self._curator.resolve_display(fi)
        else:
            di = DisplayInfo()
        display_mask = di.mask
        mask_color = self._CONTEXT_COLORS[di.mask_context]
        background_mask = di.background_mask
        background_mask_color = self._CONTEXT_COLORS[di.background_context]

        polygon_verts = (
            self._active_tool.polygon_in_progress if self._active_tool else None
        )
        roi = session.crop_roi if not self.model.viz.roi_hidden else None
        preview_roi = (
            self._roi_preview if isinstance(self._active_tool, PlaceROITool) else None
        )
        self.canvas.refresh_annotations(
            sam2_frame_state=sam2_fs,
            show_sam_points=self.model.viz.show_sam_points,
            show_sam_masks=self.model.viz.show_sam_masks,
            sam_mask_alpha=self.model.viz.sam_mask_alpha,
            mask_color=mask_color,
            display_mask=display_mask,
            background_mask=background_mask,
            background_mask_color=background_mask_color,
            annotations=session.annotations
            if self.model.viz.show_annotations
            else None,
            polygon_in_progress=polygon_verts,
            crop_roi=roi,
            preview_roi=preview_roi,
        )

        self._update_selected_border()

    def _update_selected_border(self) -> None:
        """Show a colored border based on context: curation status or selection."""
        session = self.model.active_session
        if session is None:
            self.view.setStyleSheet("QGraphicsView { border: 2px solid #444; }")
            return

        fi = session.current_frame_index
        if session.review_mode and session.review is not None and fi is not None:
            status = session.review.curation_of(fi)
            color = {
                CurationStatus.PENDING: "#CCCC00",  # yellow
                CurationStatus.ACCEPTED: "#00FF00",  # green
                CurationStatus.REJECTED: "#FF4444",  # red
                CurationStatus.EDITED: "#4488FF",  # blue
            }.get(status, "#444")
            self.view.setStyleSheet(f"QGraphicsView {{ border: 2px solid {color}; }}")
        elif fi is not None and fi in session.selected_frames:
            self.view.setStyleSheet("QGraphicsView { border: 2px solid #00FF00; }")
        else:
            self.view.setStyleSheet("QGraphicsView { border: 2px solid #444; }")

    # ======================================================================
    # SAM2
    # ======================================================================

    def _toggle_sam2(self) -> None:
        if self.model.sam2_predictor is not None:
            self.model.set_sam2_predictor(None)
            self.btn_sam2.setText("Enable SAM2")
            self.sam2_model_combo.setEnabled(True)
            if isinstance(self._active_tool, (SAM2PointTool, SAM2BoxTool)):
                self._active_tool.deactivate()
                self._active_tool = None
            self.statusBar().showMessage("SAM2 disabled", 2000)
        else:
            model_size = self.sam2_model_combo.currentText().strip() or "small"
            dlg = QProgressDialog(f"Loading SAM2 model ({model_size})…", "", 0, 0, self)
            dlg.setWindowTitle("Please wait")
            dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
            dlg.setCancelButton(None)
            dlg.setMinimumDuration(0)
            dlg.show()
            QApplication.processEvents()
            self._sam2_loading_dialog = dlg

            session = self.model.active_session
            video_path = session.video_path if session is not None else None

            def _load():
                from ..sam2_model import SAM2Predictor

                pred = SAM2Predictor(model_size=model_size)
                if video_path is not None:
                    pred.init_video(Path(video_path))
                return pred

            self._sam2_worker = _Worker(_load)
            self._sam2_worker.finished.connect(self._on_sam2_loaded)
            self._sam2_worker.error.connect(self._on_sam2_load_error)
            self._sam2_worker.start()
            self.btn_sam2.setEnabled(False)
            self.sam2_model_combo.setEnabled(False)

    def _on_sam2_loaded(self, pred) -> None:
        if self._sam2_worker is not None:
            self._sam2_worker.wait()
            self._sam2_worker = None
        if self._sam2_loading_dialog is not None:
            self._sam2_loading_dialog.close()
            self._sam2_loading_dialog = None
        self.model.set_sam2_predictor(pred)
        self.btn_sam2.setText("Disable SAM2")
        self.btn_sam2.setEnabled(True)
        self.sam2_model_combo.setEnabled(False)
        self._active_tool = SAM2PointTool(self)
        self.statusBar().showMessage(f"SAM2 ready ({pred.model_size})", 3000)

    def _on_sam2_load_error(self, err: str) -> None:
        if self._sam2_worker is not None:
            self._sam2_worker.wait()
            self._sam2_worker = None
        if self._sam2_loading_dialog is not None:
            self._sam2_loading_dialog.close()
            self._sam2_loading_dialog = None
        self.btn_sam2.setChecked(False)
        self.btn_sam2.setEnabled(True)
        self.sam2_model_combo.setEnabled(True)
        QMessageBox.warning(self, "SAM2 Error", f"Failed to load SAM2:\n{err}")
        traceback.print_exc()

    def _sam2_toggle_draw_box(self) -> None:
        self.model.set_draw_box_mode(self.btn_sam2_draw_box.isChecked())
        if isinstance(self._active_tool, (SAM2PointTool, SAM2BoxTool)):
            if self.model.viz.sam2_draw_box_mode:
                self._active_tool = SAM2BoxTool(self)
            else:
                self._active_tool = SAM2PointTool(self)

    def _sam2_predict(self) -> None:
        if self.model.sam2_predictor is None:
            return

        session = self.model.active_session
        if session is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return

        fs = session.get_or_create_frame_state(fi)

        box = np.array(fs.box) if fs.box is not None else None
        pos_points = np.array(fs.pos_points) if fs.pos_points else None
        neg_points = np.array(fs.neg_points) if fs.neg_points else None

        # No prompts — keep existing mask (e.g. from propagation)
        if box is None and pos_points is None and neg_points is None:
            return

        try:
            mask = self.model.sam2_predictor.predict_frame(
                fi,
                box=box,
                pos_points=pos_points,
                neg_points=neg_points,
            )
            session.set_frame_mask(fi, mask)
            self._refresh_canvas()
        except Exception as e:
            self.statusBar().showMessage(f"SAM2 prediction failed: {e}", 5000)
            traceback.print_exc()

    def _sam2_clear(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return
        # Curator handles review + propagated curation (Y/N/C workflow)
        if self._curator is not None and self._curator.curation_clear(fi):
            return
        # Normal mode: clear prompts and mask (not a curation action)
        fs = session.get_or_create_frame_state(fi)
        fs.current_mask = np.zeros(
            (session.vm.height, session.vm.width), dtype=np.float32
        )
        fs.pos_points = []
        fs.neg_points = []
        fs.box = None
        self.dataset.clear_mask(fi, session.video_path)
        self._refresh_canvas()

    def _sam2_clear_propagated(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        session.clear_all_propagated()
        self._refresh_sam2_prop_list()
        self._refresh_canvas()

    def _undo(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        fi = session.undo()
        if fi is None:
            self.statusBar().showMessage("Nothing to undo", 2000)
            return
        self.statusBar().showMessage("Undo", 1500)
        if session.current_frame_index == fi:
            self._sam2_predict()

    def _redo(self) -> None:
        session = self.model.active_session
        if session is None:
            return
        fi = session.redo()
        if fi is None:
            self.statusBar().showMessage("Nothing to redo", 2000)
            return
        self.statusBar().showMessage("Redo", 1500)
        if session.current_frame_index == fi:
            self._sam2_predict()

    def _sam2_add_propagated_to_labeled(self) -> None:
        session = self.model.active_session
        if session is None or self._curator is None:
            return
        exported, added = self._curator.accept_all_propagated()
        if exported == 0 and added == 0:
            self.statusBar().showMessage("No propagated frames to accept", 2000)
            return

        self._refresh_sam2_prop_list()
        self.statusBar().showMessage(
            f"Exported {exported} frames, added {added} to selected frames", 3000
        )

    def _sam2_propagate(self) -> None:
        if self.model.sam2_predictor is None:
            QMessageBox.warning(self, "SAM2", "SAM2 not enabled")
            return

        session = self.model.active_session
        if session is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return

        fs = session.sam2_frame_states.get(fi)
        seed_mask = fs.current_mask if fs is not None else None

        # Fall back to dataset mask if SAM2 state was cleaned up after save
        if seed_mask is None:
            seed_mask = self.dataset.load_mask(fi, session.video_path)

        if seed_mask is None:
            QMessageBox.warning(
                self, "SAM2", "No mask on current frame to propagate from"
            )
            return

        # Clear old propagated masks (keep frames with user prompts)
        for old_fi, old_fs in list(session.sam2_frame_states.items()):
            if old_fi != fi and not old_fs.has_user_prompts:
                old_fs.current_mask = None

        job = PropagateJob(
            predictor=self.model.sam2_predictor,
            video_path=session.video_path,
            seed_fi=fi,
            seed_mask=seed_mask,
            max_frames=self.sam2_max_frames_spin.value(),
            quality_threshold=self.sam2_quality_spin.value(),
        )
        self._start_batch(job)

    def _refresh_sam2_prop_list(self) -> None:
        self.sam2_prop_list.blockSignals(True)
        self.sam2_prop_list.clear()
        session = self.model.active_session
        if session is not None:
            for fi in session.frames_with_masks():
                item = QListWidgetItem(self.sam2_prop_list)
                widget = FrameListItem(fi)
                widget.delete_clicked.connect(self._delete_from_sam2_frames)
                item.setSizeHint(widget.sizeHint())
                self.sam2_prop_list.addItem(item)
                self.sam2_prop_list.setItemWidget(item, widget)
        self.sam2_prop_list.blockSignals(False)

    def _remove_from_prop_list(self, fi: int) -> int | None:
        """Remove a single frame from the propagated list without rebuilding.

        Returns the frame index of the new current item (next, or previous
        if the removed item was last), or None if the list is now empty.
        """
        next_fi = None
        self.sam2_prop_list.blockSignals(True)
        for i in range(self.sam2_prop_list.count()):
            item = self.sam2_prop_list.item(i)
            widget = self.sam2_prop_list.itemWidget(item)
            if isinstance(widget, FrameListItem) and widget.frame_index == fi:
                self.sam2_prop_list.takeItem(i)
                row = min(i, self.sam2_prop_list.count() - 1)
                if row >= 0:
                    nxt = self.sam2_prop_list.item(row)
                    nw = self.sam2_prop_list.itemWidget(nxt)
                    if isinstance(nw, FrameListItem):
                        next_fi = nw.frame_index
                    self.sam2_prop_list.setCurrentRow(row)
                break
        self.sam2_prop_list.blockSignals(False)
        return next_fi

    def _on_prop_item_selected(
        self, current: QListWidgetItem | None, previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            return
        widget = self.sam2_prop_list.itemWidget(current)
        if not isinstance(widget, FrameListItem):
            return
        session = self.model.active_session
        if session is None:
            return
        fi = widget.frame_index
        self._save_prompted_frame()
        if not session.navigate_to_frame(fi):
            self.statusBar().showMessage(
                f"Frame {fi + 1} not in current view mode", 2000
            )

    def _delete_from_sam2_frames(self, frame_index: int) -> None:
        session = self.model.active_session
        if session is None:
            return
        if session.delete_frame_state(frame_index):
            next_fi = self._remove_from_prop_list(frame_index)
            if next_fi is not None:
                session.navigate_to_frame(next_fi)
            self._refresh_canvas()
            self.statusBar().showMessage(f"Removed SAM2 frame {frame_index + 1}", 2000)

    def _on_sam_show_points_toggled(self, checked: bool) -> None:
        self.model.set_show_sam_points(checked)

    def _on_sam_show_masks_toggled(self, checked: bool) -> None:
        self.model.set_show_sam_masks(checked)

    def _on_sam_alpha_changed(self, value: int) -> None:
        self.model.set_sam_mask_alpha(value / 100.0)
        self.sam_alpha_label.setText(f"{value}%")

    # ======================================================================
    # Batch worker helpers
    # ======================================================================

    def _start_batch(self, job: PropagateJob) -> None:
        """Launch a BatchWorker with a modal progress dialog."""
        if self._batch_worker is not None:
            QMessageBox.warning(self, "Busy", "A batch operation is already running.")
            return

        self._batch_worker = BatchWorker(job)
        self._batch_worker.progress.connect(self._on_batch_progress)
        self._batch_worker.mask_ready.connect(self._on_mask_ready)
        self._batch_worker.finished.connect(self._on_batch_finished)
        self._batch_worker.error.connect(self._on_batch_error)

        dlg = QProgressDialog("Starting...", "Cancel", 0, 1, self)
        assert dlg is not None  # PySide6 stub workaround
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.canceled.connect(self._batch_worker.cancel)
        dlg.setMinimumDuration(0)
        dlg.show()
        self._batch_progress = dlg

        self._batch_worker.start()

    def _is_batch_running(self) -> bool:
        return self._batch_worker is not None

    def _on_batch_progress(self, current: int, total: int, desc: str) -> None:
        if self._batch_progress is not None:
            self._batch_progress.setMaximum(total)
            self._batch_progress.setLabelText(desc)
            self._batch_progress.setValue(current)

    def _on_mask_ready(self, fi: int, mask: NDArray | None) -> None:
        """Handle a mask produced by propagation."""
        session = self.model.active_session
        if session is None:
            return

        # Don't overwrite frames that have user prompts —
        # those are authoritative and already in the dataset.
        fs = session.sam2_frame_states.get(fi)
        if fs is not None and fs.has_user_prompts:
            return

        session.set_frame_mask(fi, mask)

    def _on_batch_finished(self, count: int) -> None:
        self._cleanup_batch()
        self._refresh_sam2_prop_list()
        self.statusBar().showMessage(f"Propagated {count} frames", 5000)

    def _on_batch_error(self, msg: str) -> None:
        self._cleanup_batch()
        QMessageBox.warning(self, "Batch Error", msg)

    def _cleanup_batch(self) -> None:
        """Close progress dialog and clear worker reference."""
        if self._batch_progress is not None:
            self._batch_progress.close()
            self._batch_progress = None
        if self._batch_worker is not None:
            self._batch_worker.wait()
            self._batch_worker = None

    # ======================================================================
    # Export
    # ======================================================================

    # ======================================================================
    # Prediction review
    # ======================================================================

    def _import_predictions_dialog(self) -> None:
        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Predictions Directory"
        )
        if not dir_path:
            return
        predictions_dir = Path(dir_path)
        export_json = predictions_dir / "export.json"
        if not export_json.exists():
            QMessageBox.warning(
                self, "Import Error", f"No export.json found in {predictions_dir}"
            )
            return

        # Read video path from export.json
        import json

        export_data = json.loads(export_json.read_text(encoding="utf-8"))
        frames = export_data.get("frames", {})
        if not frames:
            QMessageBox.warning(self, "Import Error", "No frames in export.json")
            return

        first_frame = next(iter(frames.values()))
        video_path = first_frame.get("video", "")
        if not video_path or not Path(video_path).exists():
            QMessageBox.warning(
                self,
                "Import Error",
                f"Video not found: {video_path}",
            )
            return

        # Find or create session for this video
        session = None
        for idx, s in enumerate(self.model.sessions):
            if s.video_path == video_path:
                session = s
                self.model.set_active_session(idx)
                break
        if session is None:
            session = self.model.add_session(video_path)
            if session is not None:
                self.model.set_active_session(len(self.model.sessions) - 1)

        if session is None:
            return

        if session.has_predictions:
            reply = QMessageBox.question(
                self,
                "Replace Predictions?",
                "This video already has imported predictions. Replace them?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        labeled_fis = set(self.dataset.labeled_frames(session.video_path))
        count = session.import_predictions(predictions_dir, labeled_fis)
        self._refresh_video_list()
        self.statusBar().showMessage(
            f"Imported {count} prediction frames from {predictions_dir.name}", 5000
        )

        # Switch to Review tab
        for i in range(self.tab_widget.count()):
            if self.tab_widget.tabText(i) == "Review":
                self.tab_widget.setCurrentIndex(i)
                break
        self.review_mode_cb.blockSignals(True)
        self.review_mode_cb.setChecked(True)
        self.review_mode_cb.blockSignals(False)

    def _clear_predictions(self) -> None:
        session = self.model.active_session
        if session is None or session.review is None:
            return
        reply = QMessageBox.question(
            self,
            "Clear Predictions",
            "Remove imported predictions from this session?\n"
            "This does not delete prediction files from disk.",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        session.clear_predictions()
        self.review_mode_cb.blockSignals(True)
        self.review_mode_cb.setChecked(False)
        self.review_mode_cb.blockSignals(False)
        self._update_review_info()
        self._refresh_canvas()
        self.statusBar().showMessage("Predictions cleared", 3000)

    def _on_review_filter_changed(self, text: str) -> None:
        session = self.model.active_session
        if session is not None:
            session.set_review_filter(text.lower())

    def _on_review_mode_toggled(self, state: int) -> None:
        session = self.model.active_session
        if session is not None:
            session.set_review_mode(bool(state))
            self._update_review_info()

    def _on_only_propagated_toggled(self, state: int) -> None:
        session = self.model.active_session
        if session is not None:
            if not session.set_only_propagated(bool(state)):
                self.only_propagated_cb.blockSignals(True)
                self.only_propagated_cb.setChecked(False)
                self.only_propagated_cb.blockSignals(False)
                self.statusBar().showMessage("No propagated frames", 2000)

    def _on_curated(self, fi: int, action: str) -> None:
        """Refresh all curation-affected UI after curator processes Y/N/C."""
        self._remove_from_prop_list(fi)
        self._update_review_info()
        self._update_selected_border()
        self._refresh_canvas()

    def _review_accept(self) -> None:
        session = self.model.active_session
        if session is None or self._curator is None:
            return
        fi = session.current_frame_index
        if fi is not None:
            self._curator.curation_accept(fi)

    def _review_reject(self) -> None:
        session = self.model.active_session
        if session is None or self._curator is None:
            return
        fi = session.current_frame_index
        if fi is not None:
            self._curator.curation_reject(fi)

    def _review_redo_with_sam(self) -> None:
        """Redo With SAM: save the current SAM2 mask to the reviewed dataset and mark accepted."""
        session = self.model.active_session
        if session is None or self._curator is None:
            return
        if not (session.review_mode and session.review is not None):
            return
        fi = session.current_frame_index
        if fi is None:
            return
        if self.model.sam2_predictor is None:
            self.statusBar().showMessage("Load SAM2 first (SAM2 tab)", 3000)
            return
        fs = session.sam2_frame_states.get(fi)
        if fs is None or fs.current_mask is None:
            self.statusBar().showMessage(
                "Add SAM2 prompts first (box or point tool)", 3000
            )
            return
        self._curator.curation_redo_with_sam(fi)

    def _review_clear_mask(self) -> None:
        """Clear Mask: blank the mask in the reviewed dataset. Does not accept — user must click Accept."""
        session = self.model.active_session
        if session is None or self._curator is None:
            return
        if not (session.review_mode and session.review is not None):
            return
        fi = session.current_frame_index
        if fi is None:
            return
        if self._curator.review_clear_mask_only(fi):
            self._refresh_canvas()
            self._update_review_info()

    def _merge_dataset(self) -> None:
        """Merge accepted reviewed frames into the canonical labeled dataset."""
        session = self.model.active_session
        if session is None or session.review is None:
            return
        accepted = session.review.accepted_frames()
        if not accepted:
            QMessageBox.information(
                self, "Merge Dataset", "No accepted frames to merge."
            )
            return
        reply = QMessageBox.question(
            self,
            "Merge Dataset",
            f"Copy {len(accepted)} accepted reviewed frame(s) into the canonical\n"
            f"dataset at '{self.dataset._root}'?\n\n"
            "Reviewed frames override canonical frames on ID clash.",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        count = self.dataset.merge_from_reviewed(session.review)
        self._refresh_video_list()
        self._update_review_info()
        self.statusBar().showMessage(f"Merged {count} frame(s) into the dataset", 5000)

    def _review_accept_all_unflagged(self) -> None:
        session = self.model.active_session
        if session is None or session.review is None:
            return
        # Snapshot accepted frames before bulk accept to find newly accepted
        prev_accepted = {
            fi
            for fi, s in session.review.curation.items()
            if s in (CurationStatus.ACCEPTED, CurationStatus.EDITED)
        }
        count = session.review.accept_all_unflagged()
        # Add newly accepted frames to selected list
        for fi, s in session.review.curation.items():
            if (
                s in (CurationStatus.ACCEPTED, CurationStatus.EDITED)
                and fi not in prev_accepted
            ):
                session.select_frame(fi)
        session.curation_changed.emit()
        self._update_review_info()
        self._update_selected_border()
        self.statusBar().showMessage(f"Accepted {count} unflagged frames", 3000)

    def _review_reject_remaining(self) -> None:
        session = self.model.active_session
        if session is None or session.review is None or self._curator is None:
            return
        pending = session.review.pending_indices
        if not pending:
            self.statusBar().showMessage("No pending frames to reject", 2000)
            return
        reply = QMessageBox.question(
            self,
            "Reject Remaining",
            f"Reject {len(pending)} remaining pending frames?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        count = self._curator.reject_all_pending()
        session.rebuild_nav_indices()
        self._update_review_info()
        self._update_selected_border()
        self.statusBar().showMessage(f"Rejected {count} frames", 3000)

    def _review_next_flagged(self) -> None:
        session = self.model.active_session
        if session is None or session.review is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return
        next_fi = session.review.next_flagged(fi)
        if next_fi is not None:
            session.navigate_to_frame(next_fi)
        else:
            self.statusBar().showMessage("No more flagged frames", 2000)

    def _review_prev_flagged(self) -> None:
        session = self.model.active_session
        if session is None or session.review is None:
            return
        fi = session.current_frame_index
        if fi is None:
            return
        prev_fi = session.review.prev_flagged(fi)
        if prev_fi is not None:
            session.navigate_to_frame(prev_fi)
        else:
            self.statusBar().showMessage("No previous flagged frames", 2000)

    def _update_review_info(self) -> None:
        """Update the Review tab labels with current frame info and progress."""
        session = self.model.active_session
        if session is None or session.review is None:
            self.review_id_label.setText("ID: —")
            self.review_origin_label.setText("Origin: —")
            self.review_flags_label.setText("Flags: none")
            self.review_flags_label.setStyleSheet("")
            self.review_stats_label.setText("Area: —  Conf: —")
            self.review_status_label.setText("Status: —")
            self.review_progress_label.setText("Progress: — / —")
            return

        review = session.review
        fi = session.current_frame_index
        info = review.frame_info(fi) if fi is not None else None

        if info is not None:
            self.review_id_label.setText(f"ID: {info['frame_id']}")
            self.review_origin_label.setText(
                f"Origin: {Path(info['video']).name} frame {info['frame_index'] + 1}"
            )

            flags = info.get("flags", [])
            if flags:
                self.review_flags_label.setText(f"Flags: {', '.join(flags)}")
                self.review_flags_label.setStyleSheet(
                    "color: #FF8800; font-weight: bold;"
                )
            else:
                self.review_flags_label.setText("Flags: none")
                self.review_flags_label.setStyleSheet("color: #888;")

            qa = info.get("qa", {})
            area = qa.get("area", "—")
            conf = qa.get("confidence_mean", "—")
            if isinstance(conf, float):
                conf = f"{conf:.2f}"
            self.review_stats_label.setText(f"Area: {area}  Conf: {conf}")

            status = review.curation_of(fi)  # type: ignore[arg-type]  # fi is not None when info is not None
            self.review_status_label.setText(f"Status: {status.value}")
        else:
            self.review_id_label.setText("ID: —")
            self.review_origin_label.setText("Origin: —")
            self.review_flags_label.setText("Flags: none")
            self.review_flags_label.setStyleSheet("")
            self.review_stats_label.setText("Area: —  Conf: —")
            self.review_status_label.setText("Status: —")

        summary = review.summary()
        reviewed = summary["accepted"] + summary["rejected"] + summary["edited"]
        self.review_progress_label.setText(
            f"Progress: {reviewed} / {summary['total']} reviewed "
            f"({summary['flagged']} flagged)"
        )

    # ======================================================================
    # Close
    # ======================================================================

    def closeEvent(self, event) -> None:
        if self._batch_worker is not None:
            self._batch_worker.cancel()
            self._batch_worker.wait()
            self._cleanup_batch()
        if self._sam2_worker is not None:
            self._sam2_worker.wait()
            self._sam2_worker = None
        self._save_prompted_frame()
        self.model.save_workspace()
        self.model.save_rois()
        self._sync_export_metadata()
        session = self.model.active_session
        if session is not None:
            session.release()
        event.accept()


class LabelSettings(BaseSettings):
    """Settings for tt-label. Can be stored in ``tt-label.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-label.toml")

    workspace: str | None = Field(
        None,
        description=(
            "Path to tt-label-workspace.json (default: tt-label-workspace.json in cwd)"
        ),
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            CliSettingsSource(
                settings_cls,
                cli_parse_args=True,
                cli_implicit_flags=True,
                cli_kebab_case=True,
            ),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        workspace_path = Path(self.workspace) if self.workspace else None

        QApplication.setDesktopFileName("tt-label")
        app = QApplication(sys.argv)
        app.setApplicationName("Tongue Tracking — Label")
        app.setApplicationDisplayName("Tongue Tracking — Label")
        # Simple red/white icon for alt-tab / taskbar
        px = QPixmap(64, 64)
        px.fill(QColor(220, 50, 50))
        app.setWindowIcon(QIcon(px))
        window = MainWindow(workspace=workspace_path)
        window.show()
        sys.exit(app.exec())


def main() -> None:
    CliApp.run(LabelSettings)


if __name__ == "__main__":
    main()
