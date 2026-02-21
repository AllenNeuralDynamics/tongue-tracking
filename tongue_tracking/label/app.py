"""tt-label: PySide6 video annotation tool.

Tasks 4–9: MainWindow, state helpers, frame navigation,
annotation tools, annotation list, label stack.
SAM2/SAM3 stubs are present but not implemented (Tasks 10–11).
"""
from __future__ import annotations

import copy
import math
import sys
import traceback
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import (
    Qt,
    QThread,
    QTimer,
    Signal,
    QSize,
)
from PySide6.QtGui import (
    QAction,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .canvas import AnnotationCanvas
from .config import LabelConfig
from .io import (
    coco_dicts_to_frame_anns,
    frame_anns_to_coco_dicts,
    load_coco,
    load_settings,
    save_coco,
    save_settings,
)
from .models import (
    AppState,
    CategoryDef,
    COCOMaskAnnotation,
    COCOPointAnnotation,
    COCORectAnnotation,
    FrameAnnotations,
    PolygonInProgress,
    RectInProgress,
    SubsamplingConfig,
    VideoSettings,
)
from .video import VideoManager

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SNAP_DIST = 12.0  # pixels — close polygon when clicking near first vertex
_MAX_UNDO = 50
_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _dist(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)


def _bbox_from_pts(verts: list[tuple[float, float]]) -> list[float]:
    xs = [p[0] for p in verts]
    ys = [p[1] for p in verts]
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    return [x, y, w, h]


def _poly_area(verts: list[tuple[float, float]]) -> float:
    n = len(verts)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += verts[i][0] * verts[j][1]
        area -= verts[j][0] * verts[i][1]
    return abs(area) / 2.0


def _scan_videos(root: Path) -> list[Path]:
    """Find all video files directly inside *root* (non-recursive)."""
    results: list[Path] = []
    for p in sorted(root.glob("*")):
        if p.is_file() and p.suffix.lower() in _VIDEO_EXTS:
            results.append(p)
    return results


def _derive_output_dir(
    video_path: str,
    video_root: Optional[Path],
    label_root: Optional[Path],
) -> Path:
    """Mirror video_root structure under label_root for the given video."""
    vp = Path(video_path)
    if video_root is not None and label_root is not None:
        try:
            rel = vp.relative_to(video_root)
            return label_root / rel.parent / rel.stem
        except ValueError:
            pass
    if label_root is not None:
        return label_root / vp.stem
    return vp.parent / (vp.stem + "_labels")


# ---------------------------------------------------------------------------
# Worker thread
# ---------------------------------------------------------------------------

class _Worker(QThread):
    finished: Signal = Signal(object)
    error: Signal = Signal(str)

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self.finished.emit(self._fn())
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# AnnotationView — custom QGraphicsView
# ---------------------------------------------------------------------------

class AnnotationView(QGraphicsView):
    """QGraphicsView that emits scene-coordinate mouse signals and supports zoom."""

    mouse_pressed = Signal(float, float, Qt.MouseButton, Qt.KeyboardModifiers)
    mouse_released = Signal(float, float, Qt.MouseButton)
    mouse_moved = Signal(float, float)
    double_clicked = Signal(float, float)

    def __init__(self, scene: AnnotationCanvas, parent=None) -> None:
        super().__init__(scene, parent)
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(self.renderHints())
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self._user_zoomed = False  # Track if user has manually zoomed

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

    def mouseDoubleClickEvent(self, event) -> None:
        x, y = self._scene_pos(event)
        self.double_clicked.emit(x, y)
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)
        self._user_zoomed = True  # User has zoomed, don't auto-fit anymore

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Only auto-fit if user hasn't manually zoomed
        if not self._user_zoomed and self.scene() and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def reset_zoom(self) -> None:
        """Reset zoom to fit view - called when loading a new frame."""
        self._user_zoomed = False
        if self.scene() and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


# ---------------------------------------------------------------------------
# MainWindow
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """3-panel QMainWindow for tt-label annotation."""

    def __init__(self, config: LabelConfig) -> None:
        super().__init__()
        self.config = config
        self.state = AppState()
        self._vm: Optional[VideoManager] = None  # active VideoManager
        self._workers: list[_Worker] = []
        self._img_w: int = 0
        self._img_h: int = 0
        self._rect_drag_active: bool = False
        self._rect_drag_start: tuple[float, float] = (0.0, 0.0)

        # Debounce slider seeks so rapid dragging doesn't queue dozens of decodes
        self._seek_timer = QTimer()
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(40)  # ms — coalesce seeks within a 40 ms window
        self._seek_pending_pos: Optional[int] = None
        self._seek_timer.timeout.connect(self._flush_seek)

        self.setWindowTitle("tt-label")
        self.resize(1400, 900)

        self._build_ui()
        self._connect_signals()
        self._apply_shortcuts()

        # Populate video list if video_root is configured
        if config.video_root and config.video_root.is_dir():
            self._populate_video_list_from_root(config.video_root)

    # =========================================================================
    # UI construction (Task 4)
    # =========================================================================

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # ── Splitter (left | center | right) ─────────────────────────────────
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer_layout.addWidget(splitter, stretch=1)

        # Left panel
        left_widget = self._build_left_panel()
        splitter.addWidget(left_widget)
        splitter.setStretchFactor(0, 0)

        # Center column
        center_widget = self._build_center_panel()
        splitter.addWidget(center_widget)
        splitter.setStretchFactor(1, 1)

        # Right panel
        right_widget = self._build_right_panel()
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(2, 0)

        # Set initial sizes: left=220, center=flex, right=280
        splitter.setSizes([220, 900, 280])

        # ── Timeline at the very bottom ───────────────────────────────────────
        timeline_widget = self._build_timeline()
        outer_layout.addWidget(timeline_widget)

    def _build_left_panel(self) -> QWidget:
        w = QWidget()
        w.setMinimumWidth(180)
        w.setMaximumWidth(300)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        header = QHBoxLayout()
        header.addWidget(QLabel("Videos"))
        header.addStretch()
        gear_btn = QPushButton("\u2699")
        gear_btn.setFixedSize(24, 24)
        gear_btn.setToolTip("Set video root / label root")
        gear_btn.clicked.connect(self._set_roots)
        header.addWidget(gear_btn)
        layout.addLayout(header)

        self.video_list = QListWidget()
        self.video_list.itemClicked.connect(self._on_video_clicked)
        layout.addWidget(self.video_list)

        return w

    def _build_center_panel(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Toolbar
        self.toolbar = QToolBar("Tools")
        self.toolbar.setIconSize(QSize(20, 20))
        layout.addWidget(self.toolbar)
        self._build_toolbar()

        # Canvas
        self.canvas = AnnotationCanvas()
        self.view = AnnotationView(self.canvas)
        self.view.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self.view, stretch=1)

        return w

    def _build_toolbar(self) -> None:
        """Populate self.toolbar with tool buttons."""
        # Tool buttons (checkable)
        self._btn_polygon = QPushButton("Polygon [1]")
        self._btn_polygon.setCheckable(True)
        self._btn_polygon.setChecked(True)
        self._btn_polygon.clicked.connect(lambda: self._set_tool("polygon"))
        self.toolbar.addWidget(self._btn_polygon)

        self._btn_rect = QPushButton("Rect [2]")
        self._btn_rect.setCheckable(True)
        self._btn_rect.clicked.connect(lambda: self._set_tool("rect"))
        self.toolbar.addWidget(self._btn_rect)

        self._btn_point = QPushButton("Point [3]")
        self._btn_point.setCheckable(True)
        self._btn_point.clicked.connect(lambda: self._set_tool("point"))
        self.toolbar.addWidget(self._btn_point)

        self.toolbar.addSeparator()

        undo_btn = QPushButton("Undo [U]")
        undo_btn.clicked.connect(self._undo)
        self.toolbar.addWidget(undo_btn)

        clear_btn = QPushButton("Clear [Del]")
        clear_btn.clicked.connect(self._clear_frame)
        self.toolbar.addWidget(clear_btn)

        self.toolbar.addSeparator()

        save_btn = QPushButton("Save [S]")
        save_btn.clicked.connect(self._save)
        self.toolbar.addWidget(save_btn)

        export_btn = QPushButton("Export Dataset")
        export_btn.clicked.connect(self._export_dataset)
        self.toolbar.addWidget(export_btn)

    def _build_right_panel(self) -> QWidget:
        w = QWidget()
        w.setMinimumWidth(220)
        w.setMaximumWidth(360)
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        # Category selector
        layout.addWidget(QLabel("Category"))
        self.cat_combo = QComboBox()
        self.cat_combo.currentIndexChanged.connect(self._on_category_changed)
        layout.addWidget(self.cat_combo)

        # Tab widget
        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget, stretch=1)

        # Annotations tab
        ann_tab = self._build_annotations_tab()
        self.tab_widget.addTab(ann_tab, "Annotations")

        # Label stack tab
        stack_tab = self._build_stack_tab()
        self.tab_widget.addTab(stack_tab, "Label Stack")

        # SAM2 tab (stub)
        if self.config.enable_sam2:
            sam2_tab = self._build_sam2_tab()
            self.tab_widget.addTab(sam2_tab, "SAM2")

        # SAM3 tab (stub)
        if self.config.enable_sam3:
            sam3_tab = self._build_sam3_tab()
            self.tab_widget.addTab(sam3_tab, "SAM3")

        return w

    def _build_annotations_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        self.ann_list_layout = QVBoxLayout(scroll_content)
        self.ann_list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.ann_list_layout.setContentsMargins(2, 2, 2, 2)
        self.ann_list_layout.setSpacing(2)
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

        return w

    def _build_stack_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add Frame [A]")
        add_btn.clicked.connect(self._add_frame_to_stack)
        btn_row.addWidget(add_btn)

        batch_btn = QPushButton("Batch Add...")
        batch_btn.clicked.connect(self._show_batch_dialog)
        btn_row.addWidget(batch_btn)
        layout.addLayout(btn_row)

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

        hint = QLabel("Click: positive point\nCtrl+click: negative point\nClick 'Draw Box' to add bounding box")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.btn_sam2_draw_box = QPushButton("Draw Box")
        self.btn_sam2_draw_box.setCheckable(True)
        self.btn_sam2_draw_box.clicked.connect(self._sam2_toggle_draw_box)
        self.btn_sam2_draw_box.setToolTip("Enable box drawing mode. Drag to create a bounding box.")
        layout.addWidget(self.btn_sam2_draw_box)

        form = QFormLayout()
        self.sam2_max_frames_spin = QSpinBox()
        self.sam2_max_frames_spin.setRange(1, 10000)
        self.sam2_max_frames_spin.setValue(100)
        form.addRow("Max frames:", self.sam2_max_frames_spin)

        self.sam2_quality_spin = QDoubleSpinBox()
        self.sam2_quality_spin.setRange(0.0, 1.0)
        self.sam2_quality_spin.setSingleStep(0.05)
        self.sam2_quality_spin.setValue(0.5)
        form.addRow("Quality threshold:", self.sam2_quality_spin)
        layout.addLayout(form)

        layout.addWidget(QPushButton("Propagate", clicked=self._sam2_propagate))
        layout.addWidget(QPushButton("Accept Current Mask", clicked=self._sam2_accept_mask))
        layout.addWidget(QPushButton("Clear Prompts", clicked=self._sam2_clear))
        layout.addWidget(QPushButton("Clear Propagated", clicked=self._sam2_clear_propagated))
        layout.addWidget(QPushButton("Export VOC", clicked=self._sam2_export_voc))

        layout.addWidget(QLabel("Propagated frames:"))
        self.sam2_prop_list = QListWidget()
        layout.addWidget(self.sam2_prop_list)

        return w

    def _build_sam3_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)

        self.btn_sam3 = QPushButton("Enable SAM3")
        self.btn_sam3.setCheckable(True)
        self.btn_sam3.clicked.connect(self._toggle_sam3)
        layout.addWidget(self.btn_sam3)

        hint = QLabel("Click: positive point\nCtrl+click: negative point\nClick 'Draw Box' to add bounding box")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        layout.addWidget(QLabel("Text prompt:"))
        self.sam3_text = QLineEdit()
        self.sam3_text.setText("There is a tongue in the image I want you to identify")
        self.sam3_text.textChanged.connect(self._on_sam3_text_changed)
        layout.addWidget(self.sam3_text)

        self.btn_sam3_draw_box = QPushButton("Draw Box")
        self.btn_sam3_draw_box.setCheckable(True)
        self.btn_sam3_draw_box.clicked.connect(self._sam3_toggle_draw_box)
        self.btn_sam3_draw_box.setToolTip("Enable box drawing mode. Drag to create a bounding box.")
        layout.addWidget(self.btn_sam3_draw_box)

        form = QFormLayout()
        self.sam3_max_frames_spin = QSpinBox()
        self.sam3_max_frames_spin.setRange(1, 10000)
        self.sam3_max_frames_spin.setValue(100)
        form.addRow("Max frames:", self.sam3_max_frames_spin)

        self.sam3_quality_spin = QDoubleSpinBox()
        self.sam3_quality_spin.setRange(0.0, 1.0)
        self.sam3_quality_spin.setSingleStep(0.05)
        self.sam3_quality_spin.setValue(0.0)
        form.addRow("Quality threshold:", self.sam3_quality_spin)
        layout.addLayout(form)

        layout.addWidget(QPushButton("Propagate", clicked=self._sam3_propagate))
        layout.addWidget(QPushButton("Accept Current Mask", clicked=self._sam3_accept_mask))
        layout.addWidget(QPushButton("Clear Prompts", clicked=self._sam3_clear))
        layout.addWidget(QPushButton("Clear Propagated", clicked=self._sam3_clear_propagated))
        layout.addWidget(QPushButton("Export VOC", clicked=self._sam3_export_voc))

        layout.addWidget(QLabel("Propagated frames:"))
        self.sam3_prop_list = QListWidget()
        layout.addWidget(self.sam3_prop_list)

        return w

    def _build_timeline(self) -> QWidget:
        w = QWidget()
        w.setFixedHeight(44)
        layout = QHBoxLayout(w)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(6)

        self._mode_btn = QPushButton("Browse")
        self._mode_btn.setCheckable(True)
        self._mode_btn.setChecked(True)
        self._mode_btn.setFixedWidth(80)
        self._mode_btn.setToolTip("Toggle Browse / Label mode")
        self._mode_btn.clicked.connect(self._toggle_browse_mode)
        layout.addWidget(self._mode_btn)

        prev_btn = QPushButton("<")
        prev_btn.setFixedWidth(28)
        prev_btn.clicked.connect(self._prev_frame)
        layout.addWidget(prev_btn)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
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

    # =========================================================================
    # Signal connections + shortcuts
    # =========================================================================

    def _connect_signals(self) -> None:
        self.view.mouse_pressed.connect(self._on_mouse_press)
        self.view.mouse_released.connect(self._on_mouse_release)
        self.view.mouse_moved.connect(self._on_mouse_move)
        self.view.double_clicked.connect(self._on_double_click)

    def _apply_shortcuts(self) -> None:
        shortcuts = [
            (QKeySequence(Qt.Key.Key_Left), self._prev_frame),
            (QKeySequence(Qt.Key.Key_Right), self._next_frame),
            (QKeySequence("S"), self._save),
            (QKeySequence("A"), self._add_frame_to_stack),
            (QKeySequence("U"), self._undo),
            (QKeySequence(Qt.Key.Key_Delete), self._clear_frame),
            (QKeySequence("1"), lambda: self._set_tool("polygon")),
            (QKeySequence("2"), lambda: self._set_tool("rect")),
            (QKeySequence("3"), lambda: self._set_tool("point")),
            (QKeySequence(Qt.Key.Key_Return), self._finalize_polygon),
            (QKeySequence(Qt.Key.Key_Enter), self._finalize_polygon),
            (QKeySequence(Qt.Key.Key_Escape), self._cancel_wip),
        ]
        for seq, slot in shortcuts:
            sc = QShortcut(seq, self)
            sc.activated.connect(slot)

    # =========================================================================
    # State helpers (Task 5)
    # =========================================================================

    def _active_video(self) -> Optional[VideoSettings]:
        if self.state.active_video_index is None:
            return None
        idx = self.state.active_video_index
        if 0 <= idx < len(self.state.open_videos):
            return self.state.open_videos[idx]
        return None

    def _current_frame_idx(self) -> Optional[int]:
        """Return the actual video frame index based on current mode."""
        vs = self._active_video()
        if vs is None:
            return None
        pos = self.state.current_frame_pos
        if self.state.browse_mode:
            indices = self.state.subsampled_indices
            if 0 <= pos < len(indices):
                return indices[pos]
            return None
        else:
            # Label mode: navigate label_stack sorted
            stack = sorted(self.state.label_stack.get(vs.video_path, []))
            if 0 <= pos < len(stack):
                return stack[pos]
            return None

    def _get_label_stack(self) -> list[int]:
        vs = self._active_video()
        if vs is None:
            return []
        return self.state.label_stack.get(vs.video_path, [])

    def _get_or_create_frame_anns(self) -> Optional[FrameAnnotations]:
        vs = self._active_video()
        fi = self._current_frame_idx()
        if vs is None or fi is None:
            return None
        anns = self.state.annotations.setdefault(vs.video_path, {})
        if fi not in anns:
            anns[fi] = FrameAnnotations(frame_index=fi)
        return anns[fi]

    def _push_undo(self) -> None:
        vs = self._active_video()
        if vs is None:
            return
        snapshot = copy.deepcopy(self.state.annotations.get(vs.video_path, {}))
        self.state.undo_stack.append(snapshot)
        if len(self.state.undo_stack) > _MAX_UNDO:
            self.state.undo_stack.pop(0)

    def _refresh_canvas(self) -> None:
        self.canvas.refresh_annotations(self.state, self._img_w, self._img_h)

    def _refresh_video_list(self) -> None:
        self.video_list.clear()
        for vs in self.state.open_videos:
            item = QListWidgetItem(Path(vs.video_path).name)
            item.setData(Qt.ItemDataRole.UserRole, vs.video_path)
            item.setToolTip(vs.video_path)
            self.video_list.addItem(item)

    def _populate_video_list_from_root(self, root: Path) -> None:
        """Scan root for videos and add them to state if not already present."""
        existing = {vs.video_path for vs in self.state.open_videos}
        for vp in _scan_videos(root):
            vp_str = str(vp)
            if vp_str not in existing:
                out_dir = _derive_output_dir(vp_str, self.config.video_root, self.config.label_root)
                # Try loading existing settings
                settings_path = Path(out_dir) / "settings.json"
                if settings_path.exists():
                    try:
                        vs = load_settings(settings_path)
                    except Exception:
                        vs = self._make_default_video_settings(vp_str)
                else:
                    vs = self._make_default_video_settings(vp_str)
                self.state.open_videos.append(vs)
        self._refresh_video_list()

    def _make_default_video_settings(self, video_path: str) -> VideoSettings:
        out_dir = _derive_output_dir(video_path, self.config.video_root, self.config.label_root)
        cats = [
            CategoryDef(id=i + 1, name=name)
            for i, name in enumerate(self.config.default_categories)
        ]
        return VideoSettings(
            video_path=video_path,
            output_dir=str(out_dir),
            subsampling=SubsamplingConfig(
                mode="every_n", every_n=self.config.every_n_frames
            ),
            categories=cats,
        )

    def _on_video_clicked(self, item: QListWidgetItem) -> None:
        video_path = item.data(Qt.ItemDataRole.UserRole)
        # Find index in open_videos
        for idx, vs in enumerate(self.state.open_videos):
            if vs.video_path == video_path:
                self.state.active_video_index = idx
                break
        else:
            return

        vs = self._active_video()
        if vs is None:
            return

        # Release old VideoManager
        if self._vm is not None:
            self._vm.release()
            self._vm = None

        # Open new VideoManager (synchronous — fast)
        try:
            self._vm = VideoManager(vs.video_path)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Cannot open video:\n{e}")
            return

        # Compute subsampled indices
        self.state.subsampled_indices = self._vm.get_subsampled_indices(vs.subsampling)
        self.state.current_frame_pos = 0
        self.state.browse_mode = True

        # Image dimensions (after crop)
        self._img_w, self._img_h = self._vm.get_frame_shape(vs.crop_roi)

        # Load existing COCO annotations if present
        coco_path = Path(vs.output_dir) / "annotations.json"
        if coco_path.exists():
            try:
                dataset = load_coco(coco_path)
                frame_anns = coco_dicts_to_frame_anns(dataset)
                self.state.annotations[vs.video_path] = frame_anns
            except Exception as e:
                print(f"Warning: could not load annotations: {e}")

        self._refresh_category_combo()
        self._update_timeline()
        self._goto_frame(0)

    def _set_roots(self) -> None:
        """Open dialogs to set video_root and label_root, then save TOML."""
        video_root = QFileDialog.getExistingDirectory(
            self, "Select Video Root Directory",
            str(self.config.video_root) if self.config.video_root else "",
        )
        if not video_root:
            return
        self.config.video_root = Path(video_root)

        label_root = QFileDialog.getExistingDirectory(
            self, "Select Label Root Directory",
            str(self.config.label_root) if self.config.label_root else video_root,
        )
        if label_root:
            self.config.label_root = Path(label_root)

        # Save to TOML
        toml_path = self.config.config_file or Path("tt-label.toml")
        try:
            self.config.save_to_toml(toml_path)
            self.config.config_file = toml_path
        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Could not save config:\n{e}")

        # Scan for videos
        self._populate_video_list_from_root(self.config.video_root)

    def _refresh_category_combo(self) -> None:
        self.cat_combo.blockSignals(True)
        self.cat_combo.clear()
        vs = self._active_video()
        if vs is None:
            self.cat_combo.blockSignals(False)
            return
        for cat in vs.categories:
            self.cat_combo.addItem(cat.name, userData=cat.id)
        # Select the active category
        for i in range(self.cat_combo.count()):
            if self.cat_combo.itemData(i) == self.state.active_category_id:
                self.cat_combo.setCurrentIndex(i)
                break
        self.cat_combo.blockSignals(False)

    def _on_category_changed(self, idx: int) -> None:
        if idx < 0:
            return
        cat_id = self.cat_combo.itemData(idx)
        if cat_id is not None:
            self.state.active_category_id = cat_id

    # =========================================================================
    # Frame navigation (Task 6)
    # =========================================================================

    def _goto_frame(self, pos: int) -> None:
        """Navigate to position *pos* in the current navigation sequence.

        Decoding is done synchronously on the main thread.  cv2.VideoCapture
        is not thread-safe, and frame decode is fast enough (<5 ms typical)
        that background threading only causes FFmpeg async_lock assertion
        failures when seeks overlap.
        """
        vs = self._active_video()
        if vs is None or self._vm is None:
            return

        # Clamp pos to valid range
        n = self._nav_length()
        if n == 0:
            return
        pos = max(0, min(pos, n - 1))
        self.state.current_frame_pos = pos

        fi = self._current_frame_idx()
        if fi is None:
            return

        self._update_timeline()

        # VideoManager doesn't expose raw frame access; accessing _cap directly
        cap = self._vm._cap  # direct access to cv2.VideoCapture
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            return
        crop_roi = vs.crop_roi
        if crop_roi is not None:
            x, y, w, h = crop_roi.x, crop_roi.y, crop_roi.w, crop_roi.h
            frame = frame[y: y + h, x: x + w]
        self._on_frame_decoded(frame)

    def _on_frame_decoded(self, frame: np.ndarray) -> None:
        self.canvas.set_frame(frame)
        # Reset zoom to fit the new frame
        self.view.reset_zoom()
        self._refresh_canvas()
        self._refresh_ann_list()

    def _nav_length(self) -> int:
        """Number of positions in the current navigation sequence."""
        vs = self._active_video()
        if vs is None:
            return 0
        if self.state.browse_mode:
            return len(self.state.subsampled_indices)
        else:
            return len(sorted(self.state.label_stack.get(vs.video_path, [])))

    def _update_timeline(self) -> None:
        n = self._nav_length()
        pos = self.state.current_frame_pos
        maximum = max(0, n - 1)

        # Update mode button label
        if self.state.browse_mode:
            self._mode_btn.setText("Browse")
            self._mode_btn.setChecked(True)
        else:
            self._mode_btn.setText("Label")
            self._mode_btn.setChecked(False)

        # Block signals during update to avoid feedback loops
        self.frame_slider.blockSignals(True)
        self.frame_spinbox.blockSignals(True)

        self.frame_slider.setMaximum(maximum)
        self.frame_slider.setValue(pos)
        self.frame_spinbox.setMaximum(maximum)
        self.frame_spinbox.setValue(pos)
        self.total_label.setText(f"/ {maximum}")

        self.frame_slider.blockSignals(False)
        self.frame_spinbox.blockSignals(False)

    def _prev_frame(self) -> None:
        pos = self.state.current_frame_pos
        if pos > 0:
            self._goto_frame(pos - 1)

    def _next_frame(self) -> None:
        pos = self.state.current_frame_pos
        n = self._nav_length()
        if pos < n - 1:
            self._goto_frame(pos + 1)

    def _on_slider_changed(self, v: int) -> None:
        if v != self.state.current_frame_pos:
            # Debounce: coalesce rapid slider drags into a single decode
            self._seek_pending_pos = v
            self._seek_timer.start()  # restarts the timer if already running

    def _flush_seek(self) -> None:
        if self._seek_pending_pos is not None:
            self._goto_frame(self._seek_pending_pos)
            self._seek_pending_pos = None

    def _on_spinbox_changed(self) -> None:
        v = self.frame_spinbox.value()
        if v != self.state.current_frame_pos:
            self._goto_frame(v)

    def _toggle_browse_mode(self) -> None:
        self.state.browse_mode = not self.state.browse_mode
        self.state.current_frame_pos = 0
        self._update_timeline()
        self._goto_frame(0)

    # =========================================================================
    # Annotation tools (Task 7)
    # =========================================================================

    def _set_tool(self, t: str) -> None:
        self.state.tool = t
        self._cancel_wip()
        # Uncheck all, check selected
        for btn, name in [
            (self._btn_polygon, "polygon"),
            (self._btn_rect, "rect"),
            (self._btn_point, "point"),
        ]:
            btn.setChecked(name == t)

    def _finalize_polygon(self) -> None:
        wip = self.state.polygon_wip
        if wip is None or len(wip.vertices) < 3:
            return
        fi = self._current_frame_idx()
        if fi is None:
            return
        self._push_undo()
        fa = self._get_or_create_frame_anns()
        if fa is None:
            return
        verts = wip.vertices
        seg = [coord for pt in verts for coord in pt]
        bbox = _bbox_from_pts(verts)
        area = _poly_area(verts)
        ann = COCOMaskAnnotation(
            id=self.state.next_ann_id,
            image_id=fi,
            category_id=wip.category_id,
            segmentation=[seg],
            bbox=bbox,
            area=area,
        )
        self.state.next_ann_id += 1
        fa.masks.append(ann)
        self.state.polygon_wip = None
        self._refresh_canvas()
        self._refresh_ann_list()

    def _finalize_rect(self, wip: RectInProgress) -> None:
        x0, y0, x1, y1 = wip.x0, wip.y0, wip.x1, wip.y1
        bx, by = min(x0, x1), min(y0, y1)
        bw, bh = abs(x1 - x0), abs(y1 - y0)
        if bw < 2 or bh < 2:
            return
        fi = self._current_frame_idx()
        if fi is None:
            return
        self._push_undo()
        fa = self._get_or_create_frame_anns()
        if fa is None:
            return
        ann = COCORectAnnotation(
            id=self.state.next_ann_id,
            image_id=fi,
            category_id=wip.category_id,
            bbox=[bx, by, bw, bh],
            area=bw * bh,
        )
        self.state.next_ann_id += 1
        fa.rects.append(ann)
        self.state.rect_wip = None
        self._refresh_canvas()
        self._refresh_ann_list()

    def _finalize_point(self, x: float, y: float) -> None:
        fi = self._current_frame_idx()
        if fi is None:
            return
        self._push_undo()
        fa = self._get_or_create_frame_anns()
        if fa is None:
            return
        ann = COCOPointAnnotation(
            id=self.state.next_ann_id,
            image_id=fi,
            category_id=self.state.active_category_id,
            keypoints=[x, y, 2.0],
            num_keypoints=1,
        )
        self.state.next_ann_id += 1
        fa.points.append(ann)
        self._refresh_canvas()
        self._refresh_ann_list()

    def _cancel_wip(self) -> None:
        self.state.polygon_wip = None
        self.state.rect_wip = None
        self._refresh_canvas()

    def _undo(self) -> None:
        vs = self._active_video()
        if vs is None or not self.state.undo_stack:
            return
        snapshot = self.state.undo_stack.pop()
        self.state.annotations[vs.video_path] = snapshot
        self.state.polygon_wip = None
        self.state.rect_wip = None
        self._refresh_canvas()
        self._refresh_ann_list()

    def _clear_frame(self) -> None:
        fa = self._get_or_create_frame_anns()
        if fa is None:
            return
        if not (fa.masks or fa.rects or fa.points):
            return
        self._push_undo()
        fa.masks.clear()
        fa.rects.clear()
        fa.points.clear()
        self.state.polygon_wip = None
        self.state.rect_wip = None
        self.state.selected_annotation_id = None
        self._refresh_canvas()
        self._refresh_ann_list()

    def _on_mouse_move(self, x: float, y: float) -> None:
        self.state.mouse_pos = (x, y)
        
        # Handle SAM2/SAM3 box dragging
        if (self.state.sam2_mode or self.state.sam3_mode) and self.state.rect_wip is not None:
            self.state.rect_wip.x1 = x
            self.state.rect_wip.y1 = y
            self._refresh_canvas()
            return
        
        if self.state.polygon_wip is not None or self.state.rect_wip is not None:
            self._refresh_canvas()
        # Update WIP rect during drag
        if (
            self.state.rect_wip is not None
            and self._rect_drag_active
        ):
            self.state.rect_wip = RectInProgress(
                x0=self._rect_drag_start[0],
                y0=self._rect_drag_start[1],
                x1=x,
                y1=y,
                category_id=self.state.active_category_id,
            )
            self._refresh_canvas()

    def _on_mouse_press(
        self,
        x: float,
        y: float,
        btn: Qt.MouseButton,
        mods: Qt.KeyboardModifiers,
    ) -> None:
        # Dispatch to SAM2/SAM3 if active
        if self.state.sam2_mode:
            ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
            self._sam2_mouse_press(x, y, ctrl)
            return
        if self.state.sam3_mode:
            ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
            self._sam3_mouse_press(x, y, ctrl)
            return

        if btn != Qt.MouseButton.LeftButton:
            return

        tool = self.state.tool

        if tool == "polygon":
            wip = self.state.polygon_wip
            if wip is None:
                wip = PolygonInProgress(
                    vertices=[], category_id=self.state.active_category_id
                )
                self.state.polygon_wip = wip
            # Check snap to first vertex
            if len(wip.vertices) >= 3:
                fx, fy = wip.vertices[0]
                if _dist(x, y, fx, fy) < _SNAP_DIST:
                    self._finalize_polygon()
                    return
            wip.vertices.append((x, y))
            self._refresh_canvas()

        elif tool == "rect":
            self._rect_drag_active = True
            self._rect_drag_start = (x, y)
            self.state.rect_wip = RectInProgress(
                x0=x, y0=y, x1=x, y1=y,
                category_id=self.state.active_category_id,
            )
            self._refresh_canvas()

        elif tool == "point":
            self._finalize_point(x, y)

    def _on_mouse_release(
        self,
        x: float,
        y: float,
        btn: Qt.MouseButton,
    ) -> None:
        if self.state.sam2_mode:
            self._sam2_mouse_release(x, y)
            return
        if self.state.sam3_mode:
            self._sam3_mouse_release(x, y)
            return

        if btn != Qt.MouseButton.LeftButton:
            return

        if self.state.tool == "rect" and getattr(self, "_rect_drag_active", False):
            self._rect_drag_active = False
            wip = self.state.rect_wip
            if wip is not None:
                self._finalize_rect(wip)

    def _on_double_click(self, x: float, y: float) -> None:
        # Double-click finalizes polygon
        if self.state.tool == "polygon" and self.state.polygon_wip is not None:
            self._finalize_polygon()

    # =========================================================================
    # Annotation list + save (Task 8)
    # =========================================================================

    def _refresh_ann_list(self) -> None:
        # Clear existing widgets
        while self.ann_list_layout.count():
            item = self.ann_list_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()

        fa: Optional[FrameAnnotations] = None
        vs = self._active_video()
        fi = self._current_frame_idx()
        if vs is not None and fi is not None:
            fa = self.state.annotations.get(vs.video_path, {}).get(fi)

        if fa is None:
            lbl = QLabel("No annotations")
            lbl.setStyleSheet("color: gray; font-style: italic;")
            self.ann_list_layout.addWidget(lbl)
            return

        def _cat_name(cat_id: int) -> str:
            vs_ = self._active_video()
            if vs_ is None:
                return str(cat_id)
            for cat in vs_.categories:
                if cat.id == cat_id:
                    return cat.name
            return str(cat_id)

        all_anns: list[tuple[int, str, int]] = []  # (id, type_label, cat_id)
        for ann in fa.masks:
            all_anns.append((ann.id, "Polygon", ann.category_id))
        for ann in fa.rects:
            all_anns.append((ann.id, "Rect", ann.category_id))
        for ann in fa.points:
            all_anns.append((ann.id, "Point", ann.category_id))

        if not all_anns:
            lbl = QLabel("No annotations")
            lbl.setStyleSheet("color: gray; font-style: italic;")
            self.ann_list_layout.addWidget(lbl)
            return

        for ann_id, ann_type, cat_id in all_anns:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(2, 1, 2, 1)
            row_layout.setSpacing(4)

            selected = ann_id == self.state.selected_annotation_id
            label_text = f"#{ann_id} {ann_type} [{_cat_name(cat_id)}]"
            lbl = QPushButton(label_text)
            lbl.setFlat(True)
            lbl.setCheckable(True)
            lbl.setChecked(selected)
            if selected:
                lbl.setStyleSheet("font-weight: bold;")
            # Capture ann_id in closure
            lbl.clicked.connect(lambda checked, aid=ann_id: self._select_annotation(aid))
            row_layout.addWidget(lbl, stretch=1)

            del_btn = QPushButton("x")
            del_btn.setFixedWidth(22)
            del_btn.setToolTip("Delete annotation")
            del_btn.clicked.connect(lambda checked, aid=ann_id: self._delete_annotation(aid))
            row_layout.addWidget(del_btn)

            self.ann_list_layout.addWidget(row)

    def _select_annotation(self, ann_id: int) -> None:
        if self.state.selected_annotation_id == ann_id:
            self.state.selected_annotation_id = None
        else:
            self.state.selected_annotation_id = ann_id
        self._refresh_canvas()
        self._refresh_ann_list()

    def _delete_annotation(self, ann_id: int) -> None:
        self._push_undo()
        vs = self._active_video()
        fi = self._current_frame_idx()
        if vs is None or fi is None:
            return
        fa = self.state.annotations.get(vs.video_path, {}).get(fi)
        if fa is None:
            return
        fa.masks = [a for a in fa.masks if a.id != ann_id]
        fa.rects = [a for a in fa.rects if a.id != ann_id]
        fa.points = [a for a in fa.points if a.id != ann_id]
        if self.state.selected_annotation_id == ann_id:
            self.state.selected_annotation_id = None
        self._refresh_canvas()
        self._refresh_ann_list()

    def _save(self) -> None:
        """Save ALL annotations to COCO JSON + settings."""
        vs = self._active_video()
        if vs is None or self._vm is None:
            return
        frame_anns = self.state.annotations.get(vs.video_path, {})
        dataset = frame_anns_to_coco_dicts(
            frame_anns,
            vs.video_path,
            vs.categories,
            self._img_w,
            self._img_h,
        )
        out_dir = Path(vs.output_dir)
        coco_path = out_dir / "annotations.json"
        settings_path = out_dir / "settings.json"
        try:
            save_coco(dataset, coco_path)
            save_settings(vs, settings_path)
            self.statusBar().showMessage(
                f"Saved to {coco_path}", 3000
            )
        except Exception as e:
            QMessageBox.warning(self, "Save Error", str(e))

    def _export_dataset(self) -> None:
        """Save only label-stack frames as a separate COCO export."""
        vs = self._active_video()
        if vs is None or self._vm is None:
            return
        stack = sorted(self.state.label_stack.get(vs.video_path, []))
        if not stack:
            QMessageBox.information(self, "Export", "No frames in label stack.")
            return
        all_frame_anns = self.state.annotations.get(vs.video_path, {})
        # Only include stack frames that have annotations
        export_anns = {fi: all_frame_anns[fi] for fi in stack if fi in all_frame_anns}
        if not export_anns:
            QMessageBox.information(self, "Export", "No annotations found for stack frames.")
            return
        dataset = frame_anns_to_coco_dicts(
            export_anns,
            vs.video_path,
            vs.categories,
            self._img_w,
            self._img_h,
        )
        out_dir = Path(vs.output_dir)
        export_path = out_dir / "export_stack.json"
        try:
            save_coco(dataset, export_path)
            self.statusBar().showMessage(f"Exported {len(export_anns)} frames to {export_path}", 4000)
        except Exception as e:
            QMessageBox.warning(self, "Export Error", str(e))

    # =========================================================================
    # Label stack (Task 9)
    # =========================================================================

    def _add_frame_to_stack(self) -> None:
        vs = self._active_video()
        fi = self._current_frame_idx()
        if vs is None or fi is None:
            return
        stack = self.state.label_stack.setdefault(vs.video_path, [])
        if fi not in stack:
            stack.append(fi)
            self._refresh_stack_list()
            self.statusBar().showMessage(f"Frame {fi} added to label stack.", 2000)

    def _refresh_stack_list(self) -> None:
        self.stack_list.clear()
        vs = self._active_video()
        if vs is None:
            return
        stack = sorted(self.state.label_stack.get(vs.video_path, []))
        for fi in stack:
            item = QListWidgetItem(f"Frame {fi}")
            item.setData(Qt.ItemDataRole.UserRole, fi)
            self.stack_list.addItem(item)

    def _on_stack_item_clicked(self, item: QListWidgetItem) -> None:
        fi = item.data(Qt.ItemDataRole.UserRole)
        if fi is None:
            return
        vs = self._active_video()
        if vs is None:
            return
        # Find position in browse sequence
        if self.state.browse_mode:
            indices = self.state.subsampled_indices
            if fi in indices:
                pos = indices.index(fi)
                self._goto_frame(pos)
        else:
            stack = sorted(self.state.label_stack.get(vs.video_path, []))
            if fi in stack:
                pos = stack.index(fi)
                self._goto_frame(pos)

    def _show_batch_dialog(self) -> None:
        """Dialog to add N frames to the label stack (random or evenly spaced)."""
        vs = self._active_video()
        if vs is None:
            QMessageBox.information(self, "Batch Add", "No video selected.")
            return
        n_available = len(self.state.subsampled_indices)
        if n_available == 0:
            QMessageBox.information(self, "Batch Add", "No frames available.")
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Batch Add Frames to Stack")
        dlg.setMinimumWidth(300)
        layout = QVBoxLayout(dlg)

        mode_group = QGroupBox("Mode")
        mode_layout = QVBoxLayout(mode_group)
        self._batch_radio_evenly = QRadioButton("Evenly spaced")
        self._batch_radio_random = QRadioButton("Random")
        self._batch_radio_evenly.setChecked(True)
        mode_layout.addWidget(self._batch_radio_evenly)
        mode_layout.addWidget(self._batch_radio_random)
        layout.addWidget(mode_group)

        form = QFormLayout()
        n_spin = QSpinBox()
        n_spin.setRange(1, n_available)
        n_spin.setValue(min(50, n_available))
        form.addRow("Number of frames:", n_spin)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        n = n_spin.value()
        indices = self.state.subsampled_indices
        stack = self.state.label_stack.setdefault(vs.video_path, [])
        existing = set(stack)

        if self._batch_radio_evenly.isChecked():
            if n >= len(indices):
                chosen = list(indices)
            else:
                step = len(indices) / n
                chosen = [indices[int(i * step)] for i in range(n)]
        else:
            import random
            chosen = random.sample(indices, min(n, len(indices)))

        added = 0
        for fi in chosen:
            if fi not in existing:
                stack.append(fi)
                existing.add(fi)
                added += 1

        self._refresh_stack_list()
        self.statusBar().showMessage(f"Added {added} frames to label stack.", 3000)

    # =========================================================================
    # SAM2 (Task 10)
    # =========================================================================

    def _toggle_sam2(self) -> None:
        v = self._active_video()
        if v is None:
            if hasattr(self, 'btn_sam2'):
                self.btn_sam2.setChecked(False)
            QMessageBox.warning(self, "SAM2", "Open a video first")
            return

        self.state.sam2_mode = not self.state.sam2_mode

        if self.state.sam2_mode:
            self.state.polygon_wip = None
            self.state.rect_wip = None
            if self.state.sam2_predictor is None:
                progress = QProgressDialog("Loading SAM2 model…", None, 0, 0, self)
                progress.setWindowModality(Qt.WindowModality.ApplicationModal)
                progress.show()
                QApplication.processEvents()

                from ..sam2_model import SAM2Predictor

                def _init():
                    pred = SAM2Predictor(model_size="small")
                    pred.init_video(Path(v.video_path))
                    return pred

                worker = _Worker(_init)

                def _on_done(pred):
                    progress.close()
                    self.state.sam2_predictor = pred
                    if hasattr(self, 'btn_sam2'):
                        self.btn_sam2.setChecked(True)
                    self.statusBar().showMessage("SAM2 ready — click to add points, use 'Draw Box' button for bounding box", 4000)
                    self._refresh_canvas()

                def _on_err(msg):
                    progress.close()
                    self.state.sam2_mode = False
                    if hasattr(self, 'btn_sam2'):
                        self.btn_sam2.setChecked(False)
                    QMessageBox.critical(self, "SAM2 Error", msg)

                worker.finished.connect(_on_done)
                worker.error.connect(_on_err)
                self._workers.append(worker)
                worker.start()
        else:
            # Turn off — clear SAM2 prompts/mask
            self.state.sam2_box = None
            self.state.sam2_pos_points = []
            self.state.sam2_neg_points = []
            self.state.sam2_current_mask = None
            if hasattr(self, 'btn_sam2'):
                self.btn_sam2.setChecked(False)
            self._refresh_canvas()

    def _sam2_toggle_draw_box(self) -> None:
        """Toggle SAM2 draw box mode."""
        # When enabling draw box, show status message
        if hasattr(self, 'btn_sam2_draw_box') and self.btn_sam2_draw_box.isChecked():
            self.statusBar().showMessage("Draw box mode: drag to create bounding box", 2000)
        else:
            self.statusBar().showMessage("Point mode: click to add points", 2000)

    def _sam2_mouse_press(self, x: float, y: float, ctrl: bool) -> None:
        click_r = 8.0
        # Check if clicking on an existing point to delete it
        for pts_list in (self.state.sam2_pos_points, self.state.sam2_neg_points):
            for i, (px, py) in enumerate(pts_list):
                if _dist(x, y, px, py) < click_r:
                    pts_list.pop(i)
                    self._refresh_canvas()
                    self._sam2_auto_predict()
                    return
        
        # Check if in draw box mode
        draw_box_mode = hasattr(self, 'btn_sam2_draw_box') and self.btn_sam2_draw_box.isChecked()
        
        if ctrl:
            # Ctrl+click: add negative point
            self.state.sam2_neg_points.append((x, y))
            self._refresh_canvas()
            self._sam2_auto_predict()
        elif draw_box_mode and self.state.rect_wip is None:
            # Draw box mode: start box drag
            self.state.rect_wip = RectInProgress(x0=x, y0=y, x1=x, y1=y, category_id=1)
            self._refresh_canvas()
        else:
            # Default: add positive point
            self.state.sam2_pos_points.append((x, y))
            self._refresh_canvas()
            self._sam2_auto_predict()

    def _sam2_mouse_release(self, x: float, y: float) -> None:
        if self.state.rect_wip is not None:
            self.state.rect_wip.x1 = x
            self.state.rect_wip.y1 = y
            x0, y0 = self.state.rect_wip.x0, self.state.rect_wip.y0
            x1, y1 = self.state.rect_wip.x1, self.state.rect_wip.y1
            if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:
                self.state.sam2_box = [x0, y0, x1, y1]
                self._sam2_auto_predict()
                # Turn off draw box mode after creating box
                if hasattr(self, 'btn_sam2_draw_box'):
                    self.btn_sam2_draw_box.setChecked(False)
            self.state.rect_wip = None
            self._refresh_canvas()

    def _sam2_auto_predict(self) -> None:
        """Run SAM2 single-frame prediction in a worker thread."""
        if self.state.sam2_predictor is None:
            return
        # Allow prediction with just points or just box or just text
        if not self.state.sam2_box and not self.state.sam2_pos_points:
            return
        fi = self._current_frame_idx()
        if fi is None:
            return

        box = np.array(self.state.sam2_box) if self.state.sam2_box else None
        pos = np.array(self.state.sam2_pos_points) if self.state.sam2_pos_points else None
        neg = np.array(self.state.sam2_neg_points) if self.state.sam2_neg_points else None
        predictor = self.state.sam2_predictor

        def _predict():
            return predictor.predict_frame(fi, box, pos, neg)

        worker = _Worker(_predict)
        worker.finished.connect(self._on_sam2_mask)
        worker.error.connect(lambda msg: self.statusBar().showMessage(f"SAM2: {msg}", 3000))
        self._workers.append(worker)
        worker.start()

    def _on_sam2_mask(self, mask) -> None:
        self.state.sam2_current_mask = mask
        self._refresh_canvas()

    def _sam2_accept_mask(self) -> None:
        v = self._active_video()
        fi = self._current_frame_idx()
        if v is None or fi is None or self.state.sam2_current_mask is None:
            QMessageBox.warning(self, "SAM2", "No mask to accept")
            return

        mask = self.state.sam2_current_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            QMessageBox.warning(self, "SAM2", "No contours found in mask")
            return
        largest = max(contours, key=cv2.contourArea)
        approx = cv2.approxPolyDP(largest, 2.0, True)
        vertices = [(float(p[0][0]), float(p[0][1])) for p in approx]
        if len(vertices) < 3:
            QMessageBox.warning(self, "SAM2", "Polygon too small")
            return

        self._push_undo()
        flat = [c for pt in vertices for c in pt]
        xs = [pt[0] for pt in vertices]
        ys = [pt[1] for pt in vertices]
        ann = COCOMaskAnnotation(
            id=self.state.next_ann_id,
            image_id=fi,
            category_id=self.state.active_category_id,
            segmentation=[flat],
            bbox=[min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
            area=(max(xs) - min(xs)) * (max(ys) - min(ys)),
        )
        self.state.next_ann_id += 1
        self.state.annotations.setdefault(v.video_path, {}).setdefault(
            fi, FrameAnnotations(frame_index=fi)
        ).masks.append(ann)

        self.state.sam2_current_mask = None
        self.state.sam2_box = None
        self._refresh_canvas()
        self._refresh_ann_list()
        self.statusBar().showMessage("SAM2 mask accepted", 2000)

    def _sam2_clear(self) -> None:
        self.state.sam2_box = None
        self.state.sam2_pos_points = []
        self.state.sam2_neg_points = []
        self.state.sam2_current_mask = None
        self._refresh_canvas()

    def _sam2_propagate(self) -> None:
        if self.state.sam2_predictor is None or self.state.sam2_current_mask is None:
            QMessageBox.warning(self, "SAM2", "Run SAM2 prediction first")
            return
        fi = self._current_frame_idx()
        if fi is None:
            return

        max_frames = self.sam2_max_frames_spin.value()
        threshold = self.sam2_quality_spin.value()
        predictor = self.state.sam2_predictor

        progress = QProgressDialog(
            f"Propagating SAM2 (up to {max_frames} frames)…", "Cancel", 0, 0, self
        )
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.show()
        QApplication.processEvents()

        def _propagate():
            return predictor.propagate_forward(
                start_frame=fi, max_frames=max_frames, quality_threshold=threshold
            )

        worker = _Worker(_propagate)

        def _done(results):
            progress.close()
            self.state.sam2_propagated = results
            self._refresh_sam2_prop_list()
            self.statusBar().showMessage(f"Propagated {len(results)} frames", 3000)

        def _err(msg):
            progress.close()
            QMessageBox.critical(self, "SAM2 Propagation", msg)

        worker.finished.connect(_done)
        worker.error.connect(_err)
        self._workers.append(worker)
        worker.start()

    def _refresh_sam2_prop_list(self) -> None:
        if not hasattr(self, 'sam2_prop_list'):
            return
        self.sam2_prop_list.clear()
        for frame_idx, _mask, quality in self.state.sam2_propagated:
            self.sam2_prop_list.addItem(f"Frame {frame_idx}  Q:{quality:.2f}")

    def _sam2_clear_propagated(self) -> None:
        self.state.sam2_propagated = []
        self._refresh_sam2_prop_list()

    def _sam2_export_voc(self) -> None:
        if not self.state.sam2_propagated:
            QMessageBox.warning(self, "SAM2 Export", "No propagated frames to export")
            return
        v = self._active_video()
        if v is None:
            return

        fi = self._current_frame_idx()
        all_masks = []
        if fi is not None and self.state.sam2_current_mask is not None:
            all_masks.append((fi, self.state.sam2_current_mask))
        all_masks.extend((fid, m) for fid, m, _ in self.state.sam2_propagated)

        progress = QProgressDialog(
            f"Exporting {len(all_masks)} masks…", None, 0, 0, self
        )
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.show()
        QApplication.processEvents()

        from ..sam2_export import export_masks_to_voc

        def _export():
            return export_masks_to_voc(video_path=Path(v.video_path), masks=all_masks)

        worker = _Worker(_export)

        def _done(created_ids):
            progress.close()
            self.state.sam2_propagated = []
            self.state.sam2_current_mask = None
            self._refresh_sam2_prop_list()
            self._refresh_canvas()
            self.statusBar().showMessage(
                f"Exported {len(created_ids)} masks to labeled-data/", 5000
            )

        def _err(msg):
            progress.close()
            QMessageBox.critical(self, "SAM2 Export", msg)

        worker.finished.connect(_done)
        worker.error.connect(_err)
        self._workers.append(worker)
        worker.start()

    # =========================================================================
    # SAM3 (Task 11)
    # =========================================================================

    def _toggle_sam3(self) -> None:
        v = self._active_video()
        if v is None:
            if hasattr(self, 'btn_sam3'):
                self.btn_sam3.setChecked(False)
            QMessageBox.warning(self, "SAM3", "Open a video first")
            return

        # Disable SAM2 if active
        if self.state.sam2_mode:
            self.state.sam2_mode = False
            self.state.sam2_box = None
            self.state.sam2_pos_points = []
            self.state.sam2_neg_points = []
            self.state.sam2_current_mask = None
            if hasattr(self, 'btn_sam2'):
                self.btn_sam2.setChecked(False)

        self.state.sam3_mode = not self.state.sam3_mode

        if self.state.sam3_mode:
            self.state.polygon_wip = None
            self.state.rect_wip = None
            if self.state.sam3_predictor is None:
                progress = QProgressDialog("Loading SAM3 model (~1.5 GB)…", None, 0, 0, self)
                progress.setWindowModality(Qt.WindowModality.ApplicationModal)
                progress.show()
                QApplication.processEvents()

                from ..sam3_model import SAM3Predictor

                def _init():
                    pred = SAM3Predictor()
                    pred.init_video(Path(v.video_path))
                    return pred

                worker = _Worker(_init)

                def _on_done(pred):
                    progress.close()
                    self.state.sam3_predictor = pred
                    if hasattr(self, 'btn_sam3'):
                        self.btn_sam3.setChecked(True)
                    self.statusBar().showMessage("SAM3 ready — click to add points or use text prompt", 4000)

                def _on_err(msg):
                    progress.close()
                    self.state.sam3_mode = False
                    if hasattr(self, 'btn_sam3'):
                        self.btn_sam3.setChecked(False)
                    error_msg = str(msg)
                    if "gated" in error_msg.lower() or "401" in error_msg:
                        QMessageBox.critical(
                            self, "SAM3 Error",
                            "SAM3 requires access approval.\nSee README for instructions."
                        )
                    else:
                        QMessageBox.critical(self, "SAM3 Error", error_msg)

                worker.finished.connect(_on_done)
                worker.error.connect(_on_err)
                self._workers.append(worker)
                worker.start()
        else:
            self.state.sam3_box = None
            self.state.sam3_current_mask = None
            if hasattr(self, 'btn_sam3'):
                self.btn_sam3.setChecked(False)
            self._refresh_canvas()

    def _on_sam3_text_changed(self, text: str) -> None:
        self.state.sam3_text_prompt = text
        if self.state.sam3_mode and self.state.sam3_predictor is not None:
            QTimer.singleShot(300, self._sam3_run_prediction)  # debounce 300ms

    def _sam3_toggle_draw_box(self) -> None:
        """Toggle SAM3 draw box mode."""
        # When enabling draw box, show status message
        if hasattr(self, 'btn_sam3_draw_box') and self.btn_sam3_draw_box.isChecked():
            self.statusBar().showMessage("Draw box mode: drag to create bounding box", 2000)
        else:
            self.statusBar().showMessage("Point mode: click to add points", 2000)

    def _sam3_mouse_press(self, x: float, y: float, ctrl: bool) -> None:
        # Check if in draw box mode
        draw_box_mode = hasattr(self, 'btn_sam3_draw_box') and self.btn_sam3_draw_box.isChecked()
        
        if ctrl:
            # Ctrl+click: add negative point
            self.state.sam3_neg_points.append((x, y))
            self._refresh_canvas()
            QTimer.singleShot(50, self._sam3_run_prediction)
            return
        
        if draw_box_mode and self.state.rect_wip is None:
            # Draw box mode: start box drag
            self.state.rect_wip = RectInProgress(x0=x, y0=y, x1=x, y1=y, category_id=1)
            self._refresh_canvas()
        else:
            # Default: add positive point
            self.state.sam3_pos_points.append((x, y))
            self._refresh_canvas()
            QTimer.singleShot(50, self._sam3_run_prediction)

    def _sam3_mouse_release(self, x: float, y: float) -> None:
        if self.state.rect_wip is not None:
            self.state.rect_wip.x1 = x
            self.state.rect_wip.y1 = y
            x0, y0 = self.state.rect_wip.x0, self.state.rect_wip.y0
            x1, y1 = self.state.rect_wip.x1, self.state.rect_wip.y1
            if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:
                self.state.sam3_box = [x0, y0, x1, y1]
                QTimer.singleShot(50, self._sam3_run_prediction)
                # Turn off draw box mode after creating box
                if hasattr(self, 'btn_sam3_draw_box'):
                    self.btn_sam3_draw_box.setChecked(False)
            else:
                # Too small — treat as positive point
                self.state.sam3_pos_points.append((x0, y0))
                QTimer.singleShot(50, self._sam3_run_prediction)
            self.state.rect_wip = None
            self._refresh_canvas()

    def _sam3_run_prediction(self) -> None:
        if self.state.sam3_predictor is None:
            return
        fi = self._current_frame_idx()
        if fi is None:
            return
        text = self.state.sam3_text_prompt.strip()
        box = np.array(self.state.sam3_box) if self.state.sam3_box else None
        pos = np.array(self.state.sam3_pos_points) if self.state.sam3_pos_points else None
        neg = np.array(self.state.sam3_neg_points) if self.state.sam3_neg_points else None
        # Allow prediction with just text or just points or just box
        if not text and box is None and pos is None:
            return

        predictor = self.state.sam3_predictor

        def _predict():
            return predictor.predict_frame(
                frame_idx=fi,
                text_prompt=text if text else None,
                box=box,
                pos_points=pos,
                neg_points=neg,
            )

        worker = _Worker(_predict)
        worker.finished.connect(self._on_sam3_mask)
        worker.error.connect(lambda msg: self.statusBar().showMessage(f"SAM3: {msg}", 3000))
        self._workers.append(worker)
        worker.start()

    def _on_sam3_mask(self, mask) -> None:
        self.state.sam3_current_mask = mask
        self._refresh_canvas()

    def _sam3_accept_mask(self) -> None:
        v = self._active_video()
        fi = self._current_frame_idx()
        if v is None or fi is None or self.state.sam3_current_mask is None:
            QMessageBox.warning(self, "SAM3", "No mask to accept")
            return

        mask = self.state.sam3_current_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            QMessageBox.warning(self, "SAM3", "No contours found in mask")
            return
        largest = max(contours, key=cv2.contourArea)
        approx = cv2.approxPolyDP(largest, 2.0, True)
        vertices = [(float(p[0][0]), float(p[0][1])) for p in approx]
        if len(vertices) < 3:
            QMessageBox.warning(self, "SAM3", "Polygon too small")
            return

        self._push_undo()
        flat = [c for pt in vertices for c in pt]
        xs = [pt[0] for pt in vertices]
        ys = [pt[1] for pt in vertices]
        ann = COCOMaskAnnotation(
            id=self.state.next_ann_id,
            image_id=fi,
            category_id=self.state.active_category_id,
            segmentation=[flat],
            bbox=[min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
            area=(max(xs) - min(xs)) * (max(ys) - min(ys)),
        )
        self.state.next_ann_id += 1
        self.state.annotations.setdefault(v.video_path, {}).setdefault(
            fi, FrameAnnotations(frame_index=fi)
        ).masks.append(ann)

        self.state.sam3_current_mask = None
        self.state.sam3_box = None
        self._refresh_canvas()
        self._refresh_ann_list()
        self.statusBar().showMessage("SAM3 mask accepted", 2000)

    def _sam3_clear(self) -> None:
        self.state.sam3_text_prompt = "There is a tongue in the image I want you to identify"
        self.state.sam3_box = None
        self.state.sam3_pos_points = []
        self.state.sam3_neg_points = []
        self.state.sam3_current_mask = None
        if hasattr(self, 'sam3_text') and self.sam3_text is not None:
            self.sam3_text.blockSignals(True)
            self.sam3_text.setText(self.state.sam3_text_prompt)
            self.sam3_text.blockSignals(False)
        self._refresh_canvas()

    def _sam3_propagate(self) -> None:
        if self.state.sam3_predictor is None or self.state.sam3_current_mask is None:
            QMessageBox.warning(self, "SAM3", "Run SAM3 prediction first")
            return
        fi = self._current_frame_idx()
        if fi is None:
            return

        max_frames = self.sam3_max_frames_spin.value()
        threshold = self.sam3_quality_spin.value()
        predictor = self.state.sam3_predictor
        text = self.state.sam3_text_prompt.strip()
        box = np.array(self.state.sam3_box) if self.state.sam3_box else None

        progress = QProgressDialog(
            f"Propagating SAM3 (up to {max_frames} frames)…", "Cancel", 0, 0, self
        )
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.show()
        QApplication.processEvents()

        def _propagate():
            return predictor.propagate_forward(
                start_frame=fi,
                max_frames=max_frames,
                quality_threshold=threshold,
                text_prompt=text if text else None,
                box=box,
            )

        worker = _Worker(_propagate)

        def _done(results):
            progress.close()
            self.state.sam3_propagated = results
            self._refresh_sam3_prop_list()
            self.statusBar().showMessage(f"SAM3 propagated {len(results)} frames", 3000)

        def _err(msg):
            progress.close()
            QMessageBox.critical(self, "SAM3 Propagation", msg)

        worker.finished.connect(_done)
        worker.error.connect(_err)
        self._workers.append(worker)
        worker.start()

    def _refresh_sam3_prop_list(self) -> None:
        if not hasattr(self, 'sam3_prop_list'):
            return
        self.sam3_prop_list.clear()
        for frame_idx, _mask, quality in self.state.sam3_propagated:
            self.sam3_prop_list.addItem(f"Frame {frame_idx}  Q:{quality:.2f}")

    def _sam3_clear_propagated(self) -> None:
        self.state.sam3_propagated = []
        self._refresh_sam3_prop_list()

    def _sam3_export_voc(self) -> None:
        if not self.state.sam3_propagated:
            QMessageBox.warning(self, "SAM3 Export", "No propagated frames to export")
            return
        v = self._active_video()
        if v is None:
            return

        fi = self._current_frame_idx()
        all_masks = []
        if fi is not None and self.state.sam3_current_mask is not None:
            all_masks.append((fi, self.state.sam3_current_mask))
        all_masks.extend((fid, m) for fid, m, _ in self.state.sam3_propagated)

        progress = QProgressDialog(
            f"Exporting {len(all_masks)} masks…", None, 0, 0, self
        )
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.show()
        QApplication.processEvents()

        from ..sam2_export import export_masks_to_voc

        def _export():
            return export_masks_to_voc(video_path=Path(v.video_path), masks=all_masks)

        worker = _Worker(_export)

        def _done(created_ids):
            progress.close()
            self.state.sam3_propagated = []
            self.state.sam3_current_mask = None
            self._refresh_sam3_prop_list()
            self._refresh_canvas()
            self.statusBar().showMessage(
                f"Exported {len(created_ids)} masks to labeled-data/", 5000
            )

        def _err(msg):
            progress.close()
            QMessageBox.critical(self, "SAM3 Export", msg)

        worker.finished.connect(_done)
        worker.error.connect(_err)
        self._workers.append(worker)
        worker.start()

    # =========================================================================
    # Cleanup
    # =========================================================================

    def closeEvent(self, event) -> None:
        if self._vm is not None:
            self._vm.release()
        # Wait for all workers
        for w in list(self._workers):
            w.quit()
            w.wait(3000)
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    app = QApplication(sys.argv)
    config = LabelConfig.from_args()
    win = MainWindow(config)
    win.showMaximized()  # Launch window maximized
    sys.exit(app.exec())
