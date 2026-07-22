"""
Reusable I/O helpers for loading masks produced by ``tt-infer``.

Supported formats
-----------------
- ``.parquet`` — COCO RLE per frame (see :mod:`tongue_tracking.mask_rle`).
  Compact for sparse masks and the recommended format for long videos.
- ``.npz`` — Compressed packed masks. Required keys: ``packed_masks`` (uint8),
  ``shape`` (array of [frames, h, w]).
- ``.bin`` — Raw packed bits per frame with a ``.json`` sidecar of the same
  basename containing at minimum ``shape: [frames, h, w]``. The sidecar may
  also include ``bytes_per_frame``; if absent it is computed as
  ``ceil(h * w / 8)``.

Output
------
All functions return or yield arrays of dtype ``uint8`` with values in
``{0, 1}``.

Memory notes
------------
For ``.npz`` and ``.parquet`` files, :func:`iter_masks` reads the packed/encoded
data into RAM before yielding chunks.  Use ``.bin`` for true streaming over large
datasets.
"""

import json
import math
from pathlib import Path
from typing import Iterator

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_indices(n_frames: int, start, stop, step: int) -> range:
    """Return a :class:`range` of frame indices following Python slice semantics.

    Handles ``None`` bounds, negative values, and out-of-range values by
    delegating to :meth:`slice.indices`.
    """
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step!r}")
    return range(*slice(start, stop, step).indices(n_frames))


def _load_bin_meta(path: Path) -> dict:
    """Load and validate the JSON sidecar for a ``.bin`` mask file.

    Returns a dict with keys ``frames``, ``h``, ``w``, ``bytes_per_frame``.
    """
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        raise FileNotFoundError(
            f"Missing JSON sidecar for binary mask file: {sidecar}"
        )
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in sidecar {sidecar}: {exc}") from exc
    if "shape" not in meta:
        raise KeyError(f"JSON sidecar is missing required key 'shape': {sidecar}")
    shape = meta["shape"]
    if len(shape) != 3:
        raise ValueError(
            f"'shape' in {sidecar} must be [frames, h, w], got {shape!r}"
        )
    frames, h, w = int(shape[0]), int(shape[1]), int(shape[2])
    bytes_per_frame = int(meta.get("bytes_per_frame", math.ceil(h * w / 8)))
    return {"frames": frames, "h": h, "w": w, "bytes_per_frame": bytes_per_frame}


def _decode_npz(path: Path) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Load and fully decode an NPZ mask file.

    Returns ``(masks, (frames, h, w))`` where *masks* has shape
    ``(frames, h, w)`` and dtype ``uint8``.
    """
    with np.load(path) as data:
        if "packed_masks" not in data:
            raise KeyError(f"NPZ file is missing required key 'packed_masks': {path}")
        if "shape" not in data:
            raise KeyError(f"NPZ file is missing required key 'shape': {path}")
        raw_shape = data["shape"]
        if raw_shape.ndim == 0 or raw_shape.size != 3:
            raise ValueError(
                f"'shape' in {path} must have 3 elements (frames, h, w), "
                f"got array of size {raw_shape.size!r}"
            )
        frames, h, w = int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2])
        packed = data["packed_masks"]
        masks = np.unpackbits(packed)[: frames * h * w].reshape(frames, h, w)
    return masks, (frames, h, w)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_masks(
    path: str | Path,
    *,
    start: int | None = None,
    stop: int | None = None,
    step: int = 1,
) -> np.ndarray:
    """Load saved masks into a NumPy array.

    Parameters
    ----------
    path:
        Path to a ``.npz`` or ``.bin`` mask file produced by ``tt-infer``.
    start, stop, step:
        Slice parameters following Python slice semantics.  ``None`` means
        "from the beginning" / "to the end"; negative values count from the
        last frame.  *step* must be > 0.

    Returns
    -------
    np.ndarray
        Shape ``(N, H, W)``, dtype ``uint8``, values in ``{0, 1}``.
        Returns shape ``(0, H, W)`` for an empty selection.

    Raises
    ------
    ValueError
        For an unsupported file suffix or *step* <= 0.
    KeyError
        For missing required keys in the file or sidecar.
    FileNotFoundError
        For a missing ``.json`` sidecar when loading ``.bin``.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return _npz_load(path, start=start, stop=stop, step=step)
    if suffix == ".bin":
        return _bin_load(path, start=start, stop=stop, step=step)
    if suffix == ".parquet":
        return _parquet_load_masks(path, start=start, stop=stop, step=step)
    raise ValueError(
        f"Unsupported file format {suffix!r} for {path}. "
        "Expected '.npz', '.bin', or '.parquet'."
    )


def iter_masks(
    path: str | Path,
    *,
    start: int | None = None,
    stop: int | None = None,
    step: int = 1,
    chunk_size: int = 256,
) -> Iterator[np.ndarray]:
    """Iterate over masks in chunks.

    Parameters
    ----------
    path:
        Path to a ``.npz`` or ``.bin`` mask file produced by ``tt-infer``.
    start, stop, step:
        Slice parameters.  See :func:`load_masks`.
    chunk_size:
        Maximum number of frames per yielded chunk.  Must be > 0.

    Yields
    ------
    np.ndarray
        Chunks of shape ``(chunk, H, W)``, dtype ``uint8``, values ``{0, 1}``.
        The final chunk may be smaller than *chunk_size*.

    Raises
    ------
    ValueError
        For an unsupported file suffix, *step* <= 0, or *chunk_size* <= 0.
    KeyError
        For missing required keys in the file or sidecar.
    FileNotFoundError
        For a missing ``.json`` sidecar when loading ``.bin``.

    Notes
    -----
    For ``.bin`` files, chunks are read from disk on demand — memory use is
    bounded to approximately ``chunk_size * H * W`` bytes (unpacked).

    For ``.npz`` files, the full packed array is decoded into RAM once before
    iteration begins.  Use ``.bin`` for memory-efficient streaming over large
    datasets.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size!r}")
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        yield from _npz_iter(path, start=start, stop=stop, step=step, chunk_size=chunk_size)
    elif suffix == ".bin":
        yield from _bin_iter(path, start=start, stop=stop, step=step, chunk_size=chunk_size)
    elif suffix == ".parquet":
        yield from _parquet_iter_masks(
            path, start=start, stop=stop, step=step, chunk_size=chunk_size
        )
    else:
        raise ValueError(
            f"Unsupported file format {suffix!r} for {path}. "
            "Expected '.npz', '.bin', or '.parquet'."
        )


# ---------------------------------------------------------------------------
# Format-specific implementations
# ---------------------------------------------------------------------------


def _npz_load(path: Path, *, start, stop, step: int) -> np.ndarray:
    masks, (frames, h, w) = _decode_npz(path)
    indices = list(_extract_indices(frames, start, stop, step))
    if not indices:
        return np.empty((0, h, w), dtype=np.uint8)
    return masks[indices]


def _npz_iter(
    path: Path, *, start, stop, step: int, chunk_size: int
) -> Iterator[np.ndarray]:
    masks, (frames, h, w) = _decode_npz(path)
    indices = list(_extract_indices(frames, start, stop, step))
    for i in range(0, len(indices), chunk_size):
        yield masks[indices[i : i + chunk_size]]


def _bin_load(path: Path, *, start, stop, step: int) -> np.ndarray:
    meta = _load_bin_meta(path)
    frames, h, w = meta["frames"], meta["h"], meta["w"]
    bpf = meta["bytes_per_frame"]
    indices = list(_extract_indices(frames, start, stop, step))
    if not indices:
        return np.empty((0, h, w), dtype=np.uint8)
    out = np.empty((len(indices), h, w), dtype=np.uint8)
    with open(path, "rb") as f:
        for i, frame_idx in enumerate(indices):
            f.seek(frame_idx * bpf)
            raw = f.read(bpf)
            out[i] = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: h * w].reshape(h, w)
    return out


def _bin_iter(
    path: Path, *, start, stop, step: int, chunk_size: int
) -> Iterator[np.ndarray]:
    meta = _load_bin_meta(path)
    frames, h, w = meta["frames"], meta["h"], meta["w"]
    bpf = meta["bytes_per_frame"]
    indices = list(_extract_indices(frames, start, stop, step))
    if not indices:
        return
    with open(path, "rb") as f:
        for i in range(0, len(indices), chunk_size):
            chunk_idx = indices[i : i + chunk_size]
            chunk = np.empty((len(chunk_idx), h, w), dtype=np.uint8)
            for j, frame_idx in enumerate(chunk_idx):
                f.seek(frame_idx * bpf)
                raw = f.read(bpf)
                chunk[j] = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: h * w].reshape(h, w)
            yield chunk


def _parquet_load_masks(path: Path, *, start, stop, step: int) -> np.ndarray:
    from .mask_rle import _parquet_dims, parquet_load

    n_frames, _, _ = _parquet_dims(path)
    indices = list(_extract_indices(n_frames, start, stop, step))
    return parquet_load(path, indices)


def _parquet_iter_masks(
    path: Path, *, start, stop, step: int, chunk_size: int
) -> Iterator[np.ndarray]:
    from .mask_rle import _parquet_dims, parquet_iter

    n_frames, _, _ = _parquet_dims(path)
    indices = list(_extract_indices(n_frames, start, stop, step))
    yield from parquet_iter(path, indices, chunk_size)
