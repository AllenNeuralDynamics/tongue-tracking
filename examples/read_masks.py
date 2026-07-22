"""Read tongue-segmentation masks from a COCO-RLE Parquet file and view overlays.

This is the reader for the ``.parquet`` masks written by
``tt-infer --save-masks masks.parquet`` (the recommended format for long
videos; see ``examples/load_masks.py`` for the older ``.npz`` format). It is a
thin wrapper around the ``tongue_tracking`` library (``mask_rle`` for decoding,
``viz`` for rendering), so it needs the repo installed (``uv sync`` once).

Simple usage (from a Python shell or a Jupyter notebook)
--------------------------------------------------------
    from read_masks import MaskReader

    r = MaskReader("masks.parquet", "path/to/source_video.mp4")

    r.table                 # the whole metadata table, one row per video frame
    row = r.first_tongue()  # row number of the first frame with a tongue
    mask = r.segment(row)   # -> (mask_h, mask_w) uint8 0/1 mask for that row
    r.show(row)             # pop up the gray frame with the pink tongue overlay
    r.save(row, "frame.png")  # or write it to a file

Row numbers are just positions in ``r.table`` (0-based). Every row is one frame
of the source video, in order.

Command line
------------
    uv run python examples/read_masks.py masks.parquet \
        --video path/to/source_video.mp4 --row 500000 --out overlay.png
    uv run python examples/read_masks.py masks.parquet \
        --video path/to/source_video.mp4 --first-tongue --out overlay.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from tongue_tracking import viz
from tongue_tracking.mask_rle import load_rle_table, rle_to_mask


class MaskReader:
    """Load a COCO-RLE mask Parquet file and (optionally) its source video.

    Parameters
    ----------
    parquet_path:
        The ``.parquet`` file written by ``tt-infer --save-masks``.
    video_path:
        The original video the masks were computed from. Only needed for the
        overlay methods (:meth:`overlay`, :meth:`show`, :meth:`save`); decoding
        masks with :meth:`segment` works without it.
    """

    def __init__(self, parquet_path: str | Path, video_path: str | Path | None = None):
        self.table = load_rle_table(parquet_path)
        self.mask_h: int = self.table.attrs["mask_h"]
        self.mask_w: int = self.table.attrs["mask_w"]
        self.roi: dict | None = self.table.attrs["roi"]
        self.fps: float | None = self.table.attrs["fps"]
        self.video_path = str(video_path) if video_path is not None else None
        self._cap: cv2.VideoCapture | None = None

    # ── metadata / masks (no video needed) ──────────────────────────────────

    def info(self, row: int) -> "object":
        """Return the metadata for *row* (area, bbox, centroid, QA columns)."""
        return self.table.iloc[row]

    def segment(self, row: int) -> np.ndarray:
        """Decode *row*'s mask to a ``(mask_h, mask_w)`` uint8 0/1 array.

        The mask is in ROI space (256x256 here), matching how the model saw the
        crop. Use :meth:`segment_full_frame` to place it back on the full video
        frame.
        """
        counts = self.table.iloc[row].counts
        return rle_to_mask(counts, self.mask_h, self.mask_w)

    def segment_full_frame(self, row: int, frame_h: int, frame_w: int) -> np.ndarray:
        """Same mask as :meth:`segment`, pasted onto a full-frame canvas at the ROI."""
        return viz.place_mask_in_frame(self.segment(row), self.roi, frame_h, frame_w)

    def first_tongue(self) -> int | None:
        """Row number of the first frame with any tongue (``area > 0``)."""
        hits = self.table.index[self.table.area > 0]
        return int(hits[0]) if len(hits) else None

    # ── overlay rendering (needs the video) ─────────────────────────────────

    def frame(self, row: int) -> np.ndarray:
        """Read the source-video frame for *row* as a BGR image."""
        if self.video_path is None:
            raise ValueError("MaskReader was created without a video_path")
        if self._cap is None:
            self._cap = cv2.VideoCapture(self.video_path)
            if not self._cap.isOpened():
                raise RuntimeError(f"could not open video {self.video_path}")
        frame_index = int(self.table.iloc[row].frame_index)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame_bgr = self._cap.read()
        if not ok:
            raise RuntimeError(f"could not read frame {frame_index} from the video")
        return frame_bgr

    def overlay(self, row: int, draw_box: bool = True) -> np.ndarray:
        """Full-frame BGR image: the gray source frame with the tongue in pink."""
        return viz.render_gray_overlay(
            self.frame(row), self.segment(row), self.roi, draw_box=draw_box
        )

    def show(self, row: int, draw_box: bool = True) -> None:
        """Display the overlay inline (matplotlib) with a summary title."""
        import matplotlib.pyplot as plt

        img = self.overlay(row, draw_box=draw_box)
        r = self.table.iloc[row]
        plt.figure(figsize=(7, 7))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(
            f"row {row}   frame {int(r.frame_index)}   area={int(r.area)} px   "
            f"components={int(r.num_components)}"
        )
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    def save(self, row: int, out_path: str | Path, draw_box: bool = True) -> str:
        """Render the overlay for *row* and write it to *out_path* (PNG/JPG)."""
        cv2.imwrite(str(out_path), self.overlay(row, draw_box=draw_box))
        return str(out_path)

    def close(self) -> None:
        """Release the video handle (optional; also runs at garbage collection)."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __del__(self):  # best-effort cleanup
        self.close()


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parquet", help="COCO-RLE mask .parquet file")
    ap.add_argument("--video", help="source video (needed for overlay output)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--row", type=int, help="row number to render")
    g.add_argument(
        "--first-tongue",
        action="store_true",
        help="render the first frame that has a tongue",
    )
    ap.add_argument("--out", help="write the overlay PNG here instead of showing it")
    ap.add_argument(
        "--no-box", action="store_true", help="do not draw the white ROI rectangle"
    )
    args = ap.parse_args()

    r = MaskReader(args.parquet, args.video)
    print(
        f"{len(r.table):,} frames | mask {r.mask_h}x{r.mask_w} | roi {r.roi} | "
        f"fps {r.fps:.1f}"
    )

    row = args.row
    if args.first_tongue:
        row = r.first_tongue()
        print(f"first tongue at row {row}")
    if row is None:
        return  # nothing to render (just printed the summary)

    if args.out:
        print("wrote", r.save(row, args.out, draw_box=not args.no_box))
    else:
        r.show(row, draw_box=not args.no_box)


if __name__ == "__main__":
    _main()
