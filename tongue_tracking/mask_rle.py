"""COCO-RLE mask storage in Parquet.

Segmentation masks produced by ``tt-infer`` can be written one row per frame as
COCO run-length encoding (``pycocotools``) inside a Parquet file.  RLE is compact
for the sparse single-blob masks this project produces (~100-200 B/frame vs the
fixed 8192 B/frame of ``np.packbits`` at 256x256), and every row is decodable with
standard ``pycocotools`` tooling.

Schema (one row per frame):
    frame_index     int32   -- source video frame index
    counts          binary  -- COCO compressed-RLE ``counts`` bytes (column-major)
    area            int32   -- foreground pixel count of the STORED mask
    bbox_x/y/w/h    int32   -- tight bounding box (largest component)
    cx, cy          float32 -- centroid (largest component; 0.0 if empty)
    num_components  int16   -- connected components in the RAW mask BEFORE
                               keep-largest (>1 flags noise/paw contamination)
    circularity     float32 -- 4*pi*area/perimeter^2 (1.0=circle, low=jagged)
    confidence_mean float32 -- mean model confidence over the foreground (0 if empty)

The QA columns are for downstream *flagging / temporal filtering*, not auto-reject:
real licks pass through small areas at onset/offset, so reject isolated single-frame
blobs by temporal continuity rather than a hard area threshold.

By default (``keep_largest=True``) only the largest connected component is stored,
which drops speckle false positives; ``num_components`` still records the raw count
so multi-blob frames remain flaggable.

Performance: empty frames (the vast majority) reuse a cached empty-RLE and skip all
component work; the full per-frame stat bundle runs only on non-empty frames.

File-level metadata (``schema.metadata``): ``format=coco_rle``, ``mask_h``,
``mask_w``, ``roi`` (JSON), ``fps``.

Decode a single row with :func:`rle_to_mask`, or load the whole table with
:func:`load_rle_table`.  :mod:`tongue_tracking.io` (``load_masks`` / ``iter_masks``)
also understands ``.parquet`` files written here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from pycocotools import mask as _coco


# ── Encode / decode a single mask ──────────────────────────────────────────────


def mask_to_rle(mask: np.ndarray) -> dict:
    """Encode a ``(H, W)`` uint8 0/1 mask as a COCO RLE dict ``{size, counts}``."""
    return dict(_coco.encode(np.asfortranarray(mask.astype(np.uint8))))


def rle_to_mask(counts: bytes, h: int, w: int) -> np.ndarray:
    """Decode COCO ``counts`` bytes back to a ``(h, w)`` uint8 0/1 mask."""
    return _coco.decode({"size": [h, w], "counts": counts})


# ── Streaming Parquet writer ────────────────────────────────────────────────────


class ParquetMaskWriter:
    """Stream per-frame COCO-RLE rows to a Parquet file in fixed-size batches.

    Memory is bounded to one batch (``batch_rows``) regardless of video length, so
    this scales to millions of frames without buffering the whole track in RAM.
    """

    def __init__(
        self,
        path: str | Path,
        mask_h: int,
        mask_w: int,
        roi: dict | None,
        fps: float,
        batch_rows: int = 250_000,
        compression: str = "zstd",
        keep_largest: bool = True,
    ) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        self._pa = pa
        self.mask_h = mask_h
        self.mask_w = mask_w
        self.keep_largest = keep_largest
        self.count = 0

        # Empty-mask RLE is constant → encode once and reuse for every empty
        # frame instead of re-encoding (the vast majority of frames are empty).
        self._empty_counts = mask_to_rle(
            np.zeros((mask_h, mask_w), dtype=np.uint8)
        )["counts"]

        self._schema = pa.schema(
            [
                ("frame_index", pa.int32()),
                ("counts", pa.binary()),
                ("area", pa.int32()),
                ("bbox_x", pa.int32()),
                ("bbox_y", pa.int32()),
                ("bbox_w", pa.int32()),
                ("bbox_h", pa.int32()),
                ("cx", pa.float32()),
                ("cy", pa.float32()),
                ("num_components", pa.int16()),
                ("circularity", pa.float32()),
                ("confidence_mean", pa.float32()),
            ],
            metadata={
                b"format": b"coco_rle",
                b"mask_h": str(mask_h).encode(),
                b"mask_w": str(mask_w).encode(),
                b"roi": json.dumps(roi or {}).encode(),
                b"fps": str(fps).encode(),
                b"keep_largest": b"1" if keep_largest else b"0",
            },
        )
        self._writer = pq.ParquetWriter(str(path), self._schema, compression=compression)
        self._batch_rows = batch_rows
        self._buf: dict[str, list] = {n: [] for n in self._schema.names}

    def add(
        self,
        frame_index: int,
        mask: np.ndarray,
        confidence: np.ndarray | None = None,
    ) -> None:
        """Append one frame's mask (``(H, W)`` uint8 0/1) and its QA stats.

        Empty frames take a cached fast path; non-empty frames run a single
        ``connectedComponentsWithStats`` pass that yields component count, the
        largest component (kept when ``keep_largest``), its area, bbox, and
        centroid, plus circularity and (if given) mean confidence.
        """
        b = self._buf
        if not mask.any():
            counts = self._empty_counts
            area = ncomp = 0
            x = y = w = h = 0
            cx = cy = circ = conf = 0.0
        else:
            n_labels, labels, stats, cents = cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
            ncomp = n_labels - 1  # raw count (before keep-largest)
            li = int(stats[1:, cv2.CC_STAT_AREA].argmax()) + 1
            if self.keep_largest and ncomp > 1:
                clean = (labels == li).astype(np.uint8)
            else:
                clean = mask
            area = int(stats[li, cv2.CC_STAT_AREA])
            x = int(stats[li, cv2.CC_STAT_LEFT])
            y = int(stats[li, cv2.CC_STAT_TOP])
            w = int(stats[li, cv2.CC_STAT_WIDTH])
            h = int(stats[li, cv2.CC_STAT_HEIGHT])
            cx, cy = float(cents[li, 0]), float(cents[li, 1])
            counts = mask_to_rle(clean)["counts"]
            conf = float(confidence[clean > 0].mean()) if confidence is not None else 0.0
            contours, _ = cv2.findContours(
                clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            per = cv2.arcLength(max(contours, key=cv2.contourArea), True)
            circ = float(4 * np.pi * area / (per * per)) if per > 0 else 0.0

        b["frame_index"].append(int(frame_index))
        b["counts"].append(counts)
        b["area"].append(area)
        b["bbox_x"].append(x)
        b["bbox_y"].append(y)
        b["bbox_w"].append(w)
        b["bbox_h"].append(h)
        b["cx"].append(cx)
        b["cy"].append(cy)
        b["num_components"].append(ncomp)
        b["circularity"].append(circ)
        b["confidence_mean"].append(conf)
        self.count += 1
        if len(b["frame_index"]) >= self._batch_rows:
            self._flush()

    def _flush(self) -> None:
        if not self._buf["frame_index"]:
            return
        pa = self._pa
        batch = pa.record_batch(
            [
                pa.array(self._buf[n], type=self._schema.field(n).type)
                for n in self._schema.names
            ],
            schema=self._schema,
        )
        self._writer.write_batch(batch)
        for col in self._buf.values():
            col.clear()

    def close(self) -> None:
        self._flush()
        self._writer.close()


# ── Reader helpers ──────────────────────────────────────────────────────────────


def _parquet_dims(path: Path) -> tuple[int, int, int]:
    """Return ``(num_rows, mask_h, mask_w)`` from a mask Parquet file."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    md = pf.schema_arrow.metadata or {}
    if md.get(b"format") != b"coco_rle":
        raise ValueError(f"{path} is not a coco_rle mask Parquet file")
    return pf.metadata.num_rows, int(md[b"mask_h"]), int(md[b"mask_w"])


def load_rle_table(path: str | Path):
    """Load the full RLE table as a pandas DataFrame.

    The returned frame carries ``mask_h``, ``mask_w``, ``roi``, and ``fps`` in
    ``df.attrs``.  Decode any row's mask with ``rle_to_mask(row.counts, h, w)``.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    md = pf.schema_arrow.metadata or {}
    df = pf.read().to_pandas()
    df.attrs["mask_h"] = int(md[b"mask_h"])
    df.attrs["mask_w"] = int(md[b"mask_w"])
    df.attrs["roi"] = json.loads(md[b"roi"].decode()) if md.get(b"roi") else None
    df.attrs["fps"] = float(md[b"fps"]) if md.get(b"fps") else None
    return df


def parquet_load(path: Path, indices: list[int]) -> np.ndarray:
    """Decode the rows in *indices* (row positions) to an ``(N, H, W)`` array."""
    import pyarrow.parquet as pq

    _, h, w = _parquet_dims(path)
    if not indices:
        return np.empty((0, h, w), dtype=np.uint8)
    counts = pq.ParquetFile(str(path)).read(columns=["counts"]).column("counts").to_pylist()
    out = np.empty((len(indices), h, w), dtype=np.uint8)
    for i, j in enumerate(indices):
        out[i] = rle_to_mask(counts[j], h, w)
    return out


def parquet_iter(
    path: Path, indices: list[int], chunk_size: int
) -> Iterator[np.ndarray]:
    """Yield decoded ``(chunk, H, W)`` arrays for the rows in *indices*.

    Reads the (small) ``counts`` column fully, then decodes on demand — matching
    the in-RAM semantics of the ``.npz`` reader.  Use ``.bin`` for true streaming.
    """
    import pyarrow.parquet as pq

    _, h, w = _parquet_dims(path)
    if not indices:
        return
    counts = pq.ParquetFile(str(path)).read(columns=["counts"]).column("counts").to_pylist()
    for i in range(0, len(indices), chunk_size):
        sel = indices[i : i + chunk_size]
        chunk = np.empty((len(sel), h, w), dtype=np.uint8)
        for k, j in enumerate(sel):
            chunk[k] = rle_to_mask(counts[j], h, w)
        yield chunk
