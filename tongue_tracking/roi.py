"""
Interactively define a fixed-size ROI on a random dataset image.

The selected region is saved to roi.json and is then automatically applied
by the dataset loader (training) and the inference pipeline — neither ever
sees pixels outside the ROI.

Usage:
    uv run tt-roi                      # 64x64 ROI, picks a random image
    uv run tt-roi --size 128 96        # custom width x height
    uv run tt-roi --roi-file my.json   # save to a different path

Controls (tkinter window):
    Mouse move  — position the candidate ROI box (white outline)
    Enter/Space — confirm and save; the confirmed region turns red (stays open)
    R           — show a different random image
    Q / Esc     — close the window (last saved ROI is kept)
"""

import argparse
import json
import random
import tkinter as tk
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageTk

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


def _apply_confirmed_tint(base: Image.Image, roi: Optional[dict], scale: float) -> Image.Image:
    """Composite a transparent red tint over the confirmed ROI region.

    Returns a PIL Image (caller converts to ImageTk.PhotoImage inside a tkinter context).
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

class _ROIPicker:
    """Tkinter window for interactive ROI placement.

    Visual language
    ---------------
    - Red tint fill  : the currently *confirmed* ROI (from roi.json or last Enter)
    - White outline  : the candidate position following the mouse
    """

    def __init__(
        self,
        image_paths: list[Path],
        mask_dir: Path,
        roi_w: int,
        roi_h: int,
        scale: float,
        initial_roi: Optional[dict],
    ) -> None:
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.roi_w = roi_w
        self.roi_h = roi_h
        self.scale = scale
        self.roi_dw = max(1, round(roi_w * scale))
        self.roi_dh = max(1, round(roi_h * scale))

        self._confirmed_roi: Optional[dict] = initial_roi  # shown as red tint
        self._base: Optional[Image.Image] = None           # mask-overlaid, no tint
        self._photo: Optional[ImageTk.PhotoImage] = None   # keeps reference alive
        self._current_path: Optional[Path] = None

        self.bx = self.by = 0
        self.disp_w = self.disp_h = 1
        self.result: Optional[dict] = None

        # ── Build UI ──────────────────────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title("ROI Selector")
        self.root.resizable(False, False)
        self.root.configure(bg="#1e1e1e")

        self.canvas = tk.Canvas(self.root, cursor="crosshair", highlightthickness=0)
        self.canvas.pack()

        self.status = tk.Label(
            self.root, text="", anchor="w",
            font=("Courier", 9), bg="#1e1e1e", fg="#dddddd", padx=6, pady=3,
        )
        self.status.pack(fill="x")

        tk.Label(
            self.root,
            text="  Enter/Space: save (stay open)   |   R: new image   |   Q/Esc: close",
            font=("Courier", 8), bg="#2a2a2a", fg="#888888", padx=6, pady=3,
            anchor="w",
        ).pack(fill="x")

        # Canvas items (created once, repositioned later)
        self._bg_item = self.canvas.create_image(0, 0, anchor="nw")
        self._rect_outer = self.canvas.create_rectangle(0, 0, 1, 1, outline="white", width=2)
        self._rect_inner = self.canvas.create_rectangle(0, 0, 1, 1, outline="black", width=1)

        self._load_random()

        self.canvas.bind("<Motion>", self._on_motion)
        self.root.bind("<Key>", self._on_key)

    # ── Image management ──────────────────────────────────────────────────────

    def _load_random(self) -> None:
        self._current_path = random.choice(self.image_paths)
        self._base = _base_display(self._current_path, self.mask_dir, self.scale)
        self.disp_w, self.disp_h = self._base.size  # PIL: (width, height)
        self.canvas.config(width=self.disp_w, height=self.disp_h)
        self._refresh_photo()

    def _refresh_photo(self) -> None:
        """Re-render the canvas background with the current confirmed-ROI tint."""
        tinted = _apply_confirmed_tint(self._base, self._confirmed_roi, self.scale)
        self._photo = ImageTk.PhotoImage(tinted)
        self.canvas.itemconfig(self._bg_item, image=self._photo)

    # ── Box drawing ───────────────────────────────────────────────────────────

    def _move_box(self) -> None:
        x0, y0 = self.bx, self.by
        x1, y1 = x0 + self.roi_dw, y0 + self.roi_dh
        self.canvas.coords(self._rect_outer, x0, y0, x1, y1)
        self.canvas.coords(self._rect_inner, x0 + 1, y0 + 1, x1 - 1, y1 - 1)

    def _update_status(self) -> None:
        cursor_x = round(self.bx / self.scale)
        cursor_y = round(self.by / self.scale)
        if self._confirmed_roi:
            r = self._confirmed_roi
            saved = f"saved x={r['x']} y={r['y']}   "
        else:
            saved = "no saved ROI   "
        self.status.config(
            text=f"  {saved}|   cursor x={cursor_x} y={cursor_y}   |   {self._current_path.stem}"
        )

    # ── Event handlers ────────────────────────────────────────────────────────

    def _on_motion(self, event: tk.Event) -> None:
        self.bx = max(0, min(event.x - self.roi_dw // 2, self.disp_w - self.roi_dw))
        self.by = max(0, min(event.y - self.roi_dh // 2, self.disp_h - self.roi_dh))
        self._move_box()
        self._update_status()

    def _on_key(self, event: tk.Event) -> None:
        key = event.keysym.lower()
        if key in ("return", "space"):
            img_x = round(self.bx / self.scale)
            img_y = round(self.by / self.scale)
            self._confirmed_roi = {"x": img_x, "y": img_y, "w": self.roi_w, "h": self.roi_h}
            self.result = self._confirmed_roi
            self._refresh_photo()
            self._update_status()
            # stay open — user can keep adjusting and pressing Enter
        elif key == "r":
            self._load_random()
            self._move_box()
            self._update_status()
        elif key in ("escape", "q"):
            self.root.destroy()

    def run(self) -> Optional[dict]:
        self.root.mainloop()
        return self.result


def select_roi(
    dataset_dir: Path,
    roi_w: int,
    roi_h: int,
    display_scale: float,
    initial_roi: Optional[dict] = None,
) -> Optional[dict]:
    image_dir = dataset_dir / "JPEGImages"
    mask_dir = dataset_dir / "SegmentationClass"
    image_paths = sorted(image_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPEGImages found in {image_dir}")

    picker = _ROIPicker(image_paths, mask_dir, roi_w, roi_h, display_scale, initial_roi)
    return picker.run()


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="labeled-data")
    p.add_argument("--size", nargs=2, type=int, default=[64, 64], metavar=("W", "H"),
                   help="ROI size in pixels: width height (default: 64 64)")
    p.add_argument("--roi-file", default=str(ROI_DEFAULT_PATH),
                   help="Where to write the ROI JSON (default: roi.json)")
    p.add_argument("--scale", type=float, default=1.5,
                   help="Display scale factor (default: 1.5)")
    args = p.parse_args()

    roi_w, roi_h = args.size
    roi_path = Path(args.roi_file)

    initial_roi = load_roi(roi_path)
    if initial_roi:
        print(f"Existing ROI loaded: {initial_roi}")

    roi = select_roi(
        dataset_dir=Path(args.dataset),
        roi_w=roi_w,
        roi_h=roi_h,
        display_scale=args.scale,
        initial_roi=initial_roi,
    )

    if roi is not None:
        roi_path.write_text(json.dumps(roi, indent=2))
        print(f"ROI saved → {roi_path}: {roi}")
        print(f"\nNext steps:")
        print(f"  uv run tt-train   # img size auto-set to {roi_w}×{roi_h} from ROI")
        print(f"  uv run tt-infer --video cropped.mp4")
    else:
        print("Cancelled — no ROI saved.")


if __name__ == "__main__":
    main()
