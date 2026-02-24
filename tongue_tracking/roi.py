"""
Interactively define a fixed-size ROI on a random dataset image.

The selected region is saved to roi.json and is then automatically applied
by the dataset loader (training) and the inference pipeline — neither ever
sees pixels outside the ROI.

Usage:
    uv run tt-roi                      # 64x64 ROI, picks a random image
    uv run tt-roi --size 128 96        # custom width x height
    uv run tt-roi --roi-file my.json   # save to a different path

Controls (PySide6 window):
    Mouse move  — position the candidate ROI box (white outline)
    Enter/Space — confirm and save; the confirmed region turns red (stays open)
    R           — show a different random image
    Q / Esc     — close the window (last saved ROI is kept)
"""

import json
import random
import sys
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QVBoxLayout,
)

# Tongue mask colour (SegmentationClass PNGs)
_TONGUE_RGB = np.array([250, 50, 83], dtype=np.uint8)

ROI_DEFAULT_PATH = Path("roi.json")


# ── Shared helpers (used by dataset / train / infer too) ───────────────────────


def load_roi(roi_path: Path = ROI_DEFAULT_PATH) -> Optional[dict]:
    """Return {'x', 'y', 'w', 'h'} or None if the file doesn't exist."""
    if roi_path.exists():
        return json.loads(roi_path.read_text())
    return None


def crop_to_roi(array: np.ndarray, roi: dict) -> np.ndarray:
    """Crop a HxW or HxWxC numpy array to the saved ROI."""
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    return array[y : y + h, x : x + w]


# ── PIL helpers ────────────────────────────────────────────────────────────────


def _base_display(image_path: Path, mask_dir: Path, scale: float) -> Image.Image:
    """Load a frame, blend the tongue mask overlay, and resize for display.

    Returns the PIL Image WITHOUT any ROI tint — callers add that separately.
    """
    img_arr = np.array(Image.open(image_path).convert("RGB"))

    mask_path = mask_dir / f"{image_path.stem}.png"
    if mask_path.exists():
        mask_rgb = np.array(Image.open(mask_path).convert("RGB"))
        tongue = np.all(mask_rgb == _TONGUE_RGB, axis=-1)
        if tongue.any():
            tinted = img_arr.copy()
            tinted[tongue] = _TONGUE_RGB
            img_arr = (img_arr * 0.6 + tinted * 0.4).clip(0, 255).astype(np.uint8)

    orig_h, orig_w = img_arr.shape[:2]
    return Image.fromarray(img_arr).resize(
        (int(orig_w * scale), int(orig_h * scale)), Image.LANCZOS
    )


def _apply_confirmed_tint(
    base: Image.Image, roi: Optional[dict], scale: float
) -> Image.Image:
    """Composite a transparent red tint over the confirmed ROI region.

    Returns a PIL Image (caller converts to QPixmap inside a PySide6 context).
    """
    arr = np.array(base, dtype=np.float32)

    if roi is not None:
        x0 = max(0, round(roi["x"] * scale))
        y0 = max(0, round(roi["y"] * scale))
        x1 = min(arr.shape[1], x0 + round(roi["w"] * scale))
        y1 = min(arr.shape[0], y0 + round(roi["h"] * scale))
        if x1 > x0 and y1 > y0:
            red = np.array([220, 60, 60], dtype=np.float32)
            arr[y0:y1, x0:x1] = arr[y0:y1, x0:x1] * 0.5 + red * 0.5

    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


# ── Interactive picker ─────────────────────────────────────────────────────────


class ROIPickerDialog(QDialog):
    """PySide6 dialog for interactive ROI placement.

    Visual language:
      Red tint fill  — currently confirmed ROI (from roi.json or last Enter)
      White outline  — candidate position following the mouse
    """

    def __init__(
        self,
        image_paths: list,
        mask_dir: Path,
        roi_w: int,
        roi_h: int,
        scale: float,
        initial_roi: Optional[dict],
    ) -> None:
        super().__init__()
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.roi_w = roi_w
        self.roi_h = roi_h
        self.scale = scale
        self.roi_dw = max(1, round(roi_w * scale))
        self.roi_dh = max(1, round(roi_h * scale))
        self._confirmed_roi: Optional[dict] = initial_roi
        self._base: Optional[Image.Image] = None
        self._current_path: Optional[Path] = None
        self.result: Optional[dict] = None
        self.bx = self.by = 0
        self.disp_w = self.disp_h = 1

        self.setWindowTitle("ROI Selector")
        self.setMouseTracking(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Graphics scene + view
        self._scene = QGraphicsScene(self)
        self._view = QGraphicsView(self._scene)
        self._view.setMouseTracking(True)
        self._view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._view.setStyleSheet("background: #1e1e1e;")
        layout.addWidget(self._view)

        # Status label
        self._status_label = QLabel()
        self._status_label.setStyleSheet(
            "background:#2a2a2a; color:#ddd; padding:3px; font-family:Courier; font-size:9pt;"
        )
        layout.addWidget(self._status_label)

        # Hint label
        hint = QLabel(
            "  Enter/Space: save (stay open)   |   R: new image   |   Q/Esc: close"
        )
        hint.setStyleSheet(
            "background:#333; color:#888; padding:2px; font-family:Courier; font-size:8pt;"
        )
        layout.addWidget(hint)

        # Graphics items (created once, repositioned later)
        self._bg_item = self._scene.addPixmap(QPixmap())
        self._bg_item.setZValue(0)
        self._rect_outer = self._scene.addRect(0, 0, 1, 1, QPen(QColor("white"), 2))
        self._rect_outer.setZValue(1)
        self._rect_inner = self._scene.addRect(0, 0, 1, 1, QPen(QColor("black"), 1))
        self._rect_inner.setZValue(1)

        # Install event filter on the view to intercept mouse move
        self._view.installEventFilter(self)

        self._load_random()

    def _load_random(self) -> None:
        import random as _random

        self._current_path = _random.choice(self.image_paths)
        self._base = _base_display(self._current_path, self.mask_dir, self.scale)
        self.disp_w, self.disp_h = self._base.size  # PIL: (width, height)
        self._view.setFixedSize(self.disp_w, self.disp_h)
        self.adjustSize()
        self._refresh_photo()

    def _refresh_photo(self) -> None:
        """Re-render the canvas background with the current confirmed-ROI tint."""
        tinted = _apply_confirmed_tint(self._base, self._confirmed_roi, self.scale)
        data = tinted.tobytes("raw", "RGB")
        qimg = QImage(
            data,
            tinted.width,
            tinted.height,
            tinted.width * 3,
            QImage.Format.Format_RGB888,
        )
        px = QPixmap.fromImage(qimg.copy())
        self._bg_item.setPixmap(px)
        self._scene.setSceneRect(0, 0, tinted.width, tinted.height)

    def _move_box(self, bx: int, by: int) -> None:
        self.bx, self.by = bx, by
        self._rect_outer.setRect(bx, by, self.roi_dw, self.roi_dh)
        self._rect_inner.setRect(bx + 1, by + 1, self.roi_dw - 2, self.roi_dh - 2)
        cursor_x = round(bx / self.scale)
        cursor_y = round(by / self.scale)
        if self._confirmed_roi:
            r = self._confirmed_roi
            saved = f"saved x={r['x']} y={r['y']}   "
        else:
            saved = "no saved ROI   "
        name = self._current_path.stem if self._current_path else ""
        self._status_label.setText(
            f"  {saved}|   cursor x={cursor_x} y={cursor_y}   |   {name}"
        )

    def eventFilter(self, obj, event) -> bool:
        from PySide6.QtCore import QEvent

        if obj is self._view and event.type() == QEvent.Type.MouseMove:
            scene_pos = self._view.mapToScene(event.position().toPoint())
            bx = max(
                0, min(int(scene_pos.x()) - self.roi_dw // 2, self.disp_w - self.roi_dw)
            )
            by = max(
                0, min(int(scene_pos.y()) - self.roi_dh // 2, self.disp_h - self.roi_dh)
            )
            self._move_box(bx, by)
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Space):
            img_x = round(self.bx / self.scale)
            img_y = round(self.by / self.scale)
            self._confirmed_roi = {
                "x": img_x,
                "y": img_y,
                "w": self.roi_w,
                "h": self.roi_h,
            }
            self.result = self._confirmed_roi
            self._refresh_photo()
            self._move_box(self.bx, self.by)
        elif key == Qt.Key.Key_R:
            self._load_random()
            self._move_box(self.bx, self.by)
        elif key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
        else:
            super().keyPressEvent(event)

    def run(self) -> Optional[dict]:
        self.exec()
        return self.result


def select_roi(
    dataset_dir: Path,
    roi_w: int,
    roi_h: int,
    display_scale: float,
    initial_roi: Optional[dict] = None,
) -> Optional[dict]:
    app = QApplication.instance() or QApplication(sys.argv)

    image_dir = dataset_dir / "JPEGImages"
    mask_dir = dataset_dir / "SegmentationClass"
    image_paths = sorted(image_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPEGImages found in {image_dir}")

    picker = ROIPickerDialog(
        image_paths, mask_dir, roi_w, roi_h, display_scale, initial_roi
    )
    return picker.run()


# ── Entry point ────────────────────────────────────────────────────────────────


class RoiSettings(BaseSettings):
    """Settings for tt-roi. Can be stored in ``tt-roi.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-roi.toml")

    dataset: str = Field("labeled-data", description="Dataset directory")
    roi_width: int = Field(64, description="ROI width in pixels")
    roi_height: int = Field(64, description="ROI height in pixels")
    roi_file: str = Field(
        str(ROI_DEFAULT_PATH), description="Path to write the ROI JSON"
    )
    scale: float = Field(1.5, description="Display scale factor")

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
            CliSettingsSource(settings_cls, cli_parse_args=True),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        roi_w, roi_h = self.roi_width, self.roi_height
        roi_path = Path(self.roi_file)

        initial_roi = load_roi(roi_path)
        if initial_roi:
            print(f"Existing ROI loaded: {initial_roi}")

        roi = select_roi(
            dataset_dir=Path(self.dataset),
            roi_w=roi_w,
            roi_h=roi_h,
            display_scale=self.scale,
            initial_roi=initial_roi,
        )

        if roi is not None:
            roi_path.write_text(json.dumps(roi, indent=2))
            print(f"ROI saved → {roi_path}: {roi}")
            print(f"\nNext steps:")
            print(
                f"  uv run tt-train   # img size auto-set to {roi_w}×{roi_h} from ROI"
            )
            print(f"  uv run tt-infer --video cropped.mp4")
        else:
            print("Cancelled — no ROI saved.")


def main() -> None:
    CliApp.run(RoiSettings)


if __name__ == "__main__":
    main()
