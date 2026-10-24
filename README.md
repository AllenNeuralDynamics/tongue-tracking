# Tongue Tracking

Binary segmentation of tongue in high-speed video using a U-Net trained on hand-labeled frames.

## Setup

```bash
uv sync
```

This installs all dependencies including PyTorch with CUDA 12.6 support (requires an NVIDIA GPU with driver ≥ 525 and CUDA ≥ 12.6).

---

## Complete Workflow: Building a Labeled Dataset and Running Inference

This section walks through the complete process from raw data to trained model and predictions.

### Step 1: Download behavior sessions (Optional)

If you're working with AIND data infrastructure, you can download specific files and folders from each behavior session asset:

```bash
# Configure sessions in tt-download.toml
uv run tt-download
```

The download tool fetches every path listed in `paths` for every session, skipping entries that do not exist in a given asset.
Set `dry_run = true` to print the files that would be downloaded, including sizes when S3 reports them.

**Example configuration** (`tt-download.toml`):

```toml
sessions = ["818151_2026-02-09_21-09-07", "818152_2026-02-17_21-00-25"]
paths = [
   "behavior-videos/SideCamera/",
   "behavior/Lickometer.harp",
]
output_dir = "C:\\Data\\lickometer_benchmark"
max_workers = 4
dry_run = false
```

### Step 2: Select Region of Interest (ROI)

The tongue typically occupies a small part of the frame. Selecting a ROI significantly improves training efficiency and model performance.

ROI selection is integrated into the labeling tool (`tt-label`). The labeling tool lets you define a crop region while viewing your video and automatically saves the ROI into `labeled-data/export.json` (under the `rois` key) for use by training and inference.

### Step 3: Create initial labeled frames

You have two options for creating the initial labeled dataset:

#### Option A: SAM2-Assisted Labeling (Recommended)

Use SAM2 to quickly segment and propagate masks across video frames:

```bash
uv run tt-label
```

**Workflow in the annotation tool:**

1. **Open your video** using the "Add Video..." button
2. **Navigate to a clear frame** where the tongue is fully visible
3. **Enable SAM2** in the SAM2 tab on the right panel
4. **Draw a bounding box** around the tongue using the "Draw Box" button, then drag on the frame
5. **Add prompts** to refine the segmentation:
   - Left-click to add positive points (green) on the tongue
   - Right-click to add negative points (red) on background
   - Middle-click (or Ctrl+right-click) to remove a nearby point
   - SAM2 segments automatically after each prompt
6. **Refine** the segmentation by adding/removing points
7. **Click "Propagate"** to track across frames:
   - Set max frames (default: 10)
   - Set quality threshold (default: 0.95)
8. **Review** the propagated masks in the SAM2 tab
9. Masks are **auto-exported** to `labeled-data/` as you work

**Tips:**
- Start with a clear frame where the tongue is well-lit
- Use box + 2-3 positive points for best results
- Lower quality threshold (0.6-0.7) to propagate through challenging frames
- Higher quality threshold (0.85+) for only high-confidence masks

#### Option B: Manual Labeling

If you prefer manual annotation:

1. Use your preferred annotation tool to create RGB mask PNGs:
   - Tongue: `#FA3253` (250, 50, 83)
   - Background: `#000000` (0, 0, 0)
2. Save masks to `labeled-data/SegmentationClass/`
3. Save instance masks to `labeled-data/SegmentationObject/`
4. Add frame names to `labeled-data/ImageSets/Segmentation/default.txt`

### Step 4: Extract labeled frames from video

Before training, extract the actual video frames that correspond to your labels:

```bash
uv run tt-extract
```

This reads `labeled-data/ImageSets/Segmentation/default.txt` and extracts the listed frames from your video into `labeled-data/JPEGImages/`. Already-extracted frames are skipped automatically.

**Configuration** (`tt-extract.toml`):

```toml
video   = "cropped.mp4"      # or path to your video
dataset = "labeled-data"
split   = "default"
```

### Step 5: Train the model

Train a U-Net on your labeled dataset:

```bash
uv run tt-train --epochs 300
```

The model will automatically:
- Read ROI dimensions from `labeled-data/export.json` and use them as the network input size
- Print a ROI check at startup listing every video with `[OK]` / `[MISSING]` status
- Split data into 80% train / 20% validation (seeded for reproducibility)
- Apply data augmentation to training images
- Save checkpoints to `checkpoints/` directory

**Key outputs:**
- `checkpoints/best.pth` — Lowest validation loss
- `checkpoints/last.pth` — Latest epoch (for resuming)
- `checkpoints/train_log.jsonl` — Per-epoch metrics

**Configuration** (`tt-train.toml`):

```toml
model        = "unet"        # or "unetpp" for deeper architecture
dataset      = "labeled-data"
epochs       = 300
batch_size   = 4             # increase if VRAM allows
lr           = 1e-3
val_fraction = 0.2
seed         = 42
```

**Monitor training:**
Training progress is displayed in the terminal with loss and IoU metrics for both train and validation sets.

### Step 6: Run inference

Generate predictions on your video:

```bash
# Overlay video with segmentation masks
uv run tt-infer video.mp4 --overlay predictions/overlay.mp4

# Save per-frame masks (format is chosen from the file extension)
uv run tt-infer video.mp4 --save-masks predictions/masks.parquet   # recommended for long videos
uv run tt-infer video.mp4 --save-masks predictions/masks.npz       # compact, loads into RAM

# Both at once
uv run tt-infer video.mp4 --overlay predictions/overlay.mp4 --save-masks predictions/masks.parquet
```

**Outputs:**
- `predictions/overlay.mp4` — Video with red tongue overlay (ROI border shown if active)
- `predictions/masks.parquet` — COCO-RLE masks + per-frame stats, streamed (see "Working with saved masks" below)
- `predictions/masks.npz` — Compressed binary masks for all frames, buffered in RAM (see below)

The ROI is read automatically from `labeled-data/export.json`. A `ROI check: [OK]` / `[MISSING]` line is printed at startup.

**Configuration** (`tt-infer.toml`):

```toml
checkpoint   = "checkpoints/best.pth"
threshold    = 0.5                        # binarization threshold
export_json  = "labeled-data/export.json" # source of per-video ROIs
# no_roi     = true                       # uncomment to disable ROI cropping
```

**Advanced options:**

```bash
# Use a specific checkpoint
uv run tt-infer video.mp4 --checkpoint checkpoints/last.pth --save-masks masks.npz

# Adjust binarization threshold
uv run tt-infer video.mp4 --save-masks masks.npz --threshold 0.4

# Ignore ROI and run on full frame
uv run tt-infer video.mp4 --save-masks masks.npz --no-roi

# Point to a different export.json
uv run tt-infer video.mp4 --export-json /other/path/export.json --save-masks masks.npz
```

#### Optional GPU video decoding (Linux/NVIDIA)

OpenCV CPU decoding remains the default. To try TorchCodec/NVDEC, install the
optional extra and select it explicitly:

```bash
uv sync --extra gpu-decode
uv run --extra gpu-decode tt-infer video.mp4 --decoder torchcodec --profile \
  --save-masks predictions/masks.parquet
```

Keep `--extra gpu-decode` on subsequent `uv run` commands so uv retains the
optional dependencies. This extra uses TorchCodec 0.10 with PyTorch 2.10 and
CUDA 12.6 wheels. It requires an NVIDIA driver, a GPU supporting NVDEC for the
input codec, and FFmpeg shared libraries with CUDA/NVDEC support. The NPP runtime
is included in the extra; installing CUDA system packages is unnecessary for NPP.

`--decoder opencv` always uses CPU decoding. `--decoder auto` tries GPU decoding
and falls back to OpenCV if initialization, hardware support, or the initial
grayscale comparison fails. `--decoder torchcodec` reports these failures instead
of falling back. Failures during processing stop the run. The package's core
mask-reading API and ordinary training do not require TorchCodec.

GPU decoding keeps cropping, grayscale conversion, resizing, normalization, and
temporal context on the GPU. Full frames are copied to the CPU only for overlay
or dataset export. Exact presentation-order frame indexing preserves saved mask
indices on nonuniform timelines. Temporal neighbors are cached across batches.
Small pixel differences from decoder color conversion and resize rounding can
still change predictions near the threshold; compare masks before switching a
production workload.

GPU decoding is not always faster. Compare on the target machine with the same
checkpoint, ROI, and outputs. `--profile` reports decoder startup separately from
pipeline throughput; input queue wait includes preprocessing as well as decoding.
For a repeatable comparison without overlay, using packed mask output:

```bash
uv run --extra gpu-decode python examples/benchmark_decode.py video.mp4 \
  --checkpoint checkpoints/unet/best.pth --roi 267,195,256,256 \
  --frames 4096 --output-dir /tmp/tt-decode-benchmark
```

The benchmark alternates decoder order, excludes model warmup, and writes timings
and mask disagreement to `summary.json`. It uses eager inference to isolate the
decoder change. On Linux, `--cpu-cores 2` restricts CPU affinity to simulate a
worker with limited CPU resources. Training reads extracted JPEGs and PNG masks;
this video decoder changes inference only.

### Step 7: Iterative refinement (Optional)

If predictions aren't satisfactory:

1. **Add more labels** using SAM2:
   ```bash
   uv run tt-label
   # Label additional challenging frames, export to labeled-data/
   ```

2. **Extract new frames:**
   ```bash
   uv run tt-extract  # Skips already-extracted frames
   ```

3. **Fine-tune the model:**
   ```bash
   uv run tt-train --resume checkpoints/best.pth --new-labels --epochs 200
   ```
   
   The `--new-labels` flag:
   - Rescans the dataset to include new annotations
   - Reduces learning rate by 10× to avoid catastrophic forgetting
   - Preserves the train/val split seed

4. **Re-run inference** to check improvements:
   ```bash
   uv run tt-infer video.mp4 --overlay predictions/overlay.mp4
   ```

---

## Dataset

The labeled dataset lives in `labeled-data/` and follows the [VOC Segmentation 1.1](http://host.robots.ox.ac.uk/pascal/VOC/) layout:

```
labeled-data/
├── ImageSets/Segmentation/default.txt   # list of all frame names
├── labelmap.txt                          # class definitions
├── JPEGImages/                           # source frames extracted from the video
├── SegmentationClass/                    # RGB mask PNGs  (tongue = #FA3253, bg = #000000)
└── SegmentationObject/                   # instance masks (same frames as SegmentationClass)
```

**Classes** (from `labelmap.txt`):

| Class      | RGB          |
|------------|--------------|
| background | `0, 0, 0`    |
| tongue     | `250, 50, 83`|

### Extract frames

Frames referenced in `default.txt` are extracted once and cached in `JPEGImages/`. Re-running skips already-extracted frames.

```bash
uv run tt-extract                         # uses cropped.mp4 + labeled-data/ by default
uv run tt-extract --video path/to/video.mp4 --dataset path/to/dataset
```

---

## ROI Selection (Integrated in Labeling Tool)

ROI selection is integrated into the labeling tool (`tt-label`). When the tongue occupies only a small part of the frame, training and inference on the full image wastes compute and makes learning harder. The labeling tool includes ROI selection functionality that lets you define a fixed-size crop window while viewing and annotating your video.

ROIs are stored per-video in `labeled-data/export.json` under the `rois` key:

```json
{
  "rois": {
    "C:/Data/.../video.mp4": {"x": 88, "y": 327, "w": 64, "h": 64}
  }
}
```

Once a ROI is defined:

- `tt-train` reads ROI dimensions from `export.json` and uses them as the network input size (no manual `--img-h/--img-w` needed). A **ROI check** block is printed at startup listing `[OK]`/`[MISSING]` for every referenced video.
- `tt-infer` reads the ROI from `export.json` for the given video path, crops every frame before running the model, and — for video output — composites the prediction back into the full frame with a border marking the region. A **ROI check** line is printed at startup.
- Pass `--no-roi` to either tool to revert to full-frame mode.

See the "SAM2-Assisted Labeling" section below for how to use the ROI selection within the labeling tool.

---

## SAM2-Assisted Labeling

For quick annotation of new videos, use SAM2 (Segment Anything Model 2) to automatically segment and track the tongue across multiple frames with minimal manual input.

### Quick Start

```bash
uv run tt-label    # Open the annotation tool
```

Then:

1. **Add a video** using the "Add Video..." button in the left panel
2. **Navigate to a clear frame** showing the tongue
3. **Enable SAM2** in the SAM2 tab on the right panel
4. **Draw a bounding box** around the tongue: click "Draw Box", then drag on the frame
5. **Provide prompts** to refine the segmentation:
   - **Left-click**: Add positive point (GREEN dot) on tongue interior
   - **Right-click**: Add negative point (RED dot) on background
   - **Middle-click** (or **Ctrl+right-click**): Remove a nearby point
   - **Segmentation runs automatically** after each prompt change
6. **Refine** by adding/removing prompts (inference updates in real-time)
7. **Click "Propagate"** to automatically track across frames
   - Set max frames (default: 10)
   - Set quality threshold (default: 0.95)
8. **Review propagated masks** in SAM2 tab
9. Masks are **auto-exported** to `labeled-data/` in VOC format as you work
10. **Train U-Net** on the new data: `uv run tt-train`

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| **Left / Right** | Previous / next frame |
| **A / D** | Previous / next frame (left-hand friendly) |
| **F** | Add current frame to selected frames |
| **P** | Propagate SAM2 from current frame |
| **C** | Clear SAM2 prompts on current frame |
| **V** | Toggle annotation visibility |
| **Escape** | Exit current tool mode (box draw, annotation, etc.) |

### Mouse controls

| Input | Context | Action |
|-------|---------|--------|
| **Left-click** | SAM2 point mode | Add positive point (green) |
| **Right-click** | SAM2 point mode | Add negative point (red) |
| **Middle-click** | SAM2 point mode | Remove nearest point |
| **Ctrl+Right-click** | SAM2 point mode | Remove nearest point (alt) |
| **Drag** | SAM2 box mode | Draw bounding box |
| **Click** | Place ROI mode | Place ROI center |
| **Left-click** | Annotation point mode | Place point annotation |
| **Left-click** | Annotation polygon mode | Add polygon vertex |
| **Right-click** | Annotation polygon mode | Finalize polygon |
| **Scroll wheel** | Canvas | Zoom in / out |

### Toolbar

| Button | Action |
|--------|--------|
| **Draw ROI** | Enter crop-rectangle drawing mode |
| **Hide ROI** | Toggle ROI overlay visibility (ROI still applies) |
| **Clear ROI** | Remove the crop ROI for the current video |
| **Export Dataset** | Write all selected frames + masks to `labeled-data/` |

### SAM2 tab

| Control | Action |
|---------|--------|
| **Enable SAM2** | Load / unload the SAM2 model |
| **Draw Box** | Toggle between point and box prompt modes |
| **Show Points / Show Masks** | Toggle overlay visibility |
| **Mask Alpha** | Adjust mask overlay transparency |
| **Max frames** | Limit for propagation (default: 10) |
| **Quality threshold** | Stop propagation below this mask quality (default: 0.95) |
| **Propagate [P]** | Track mask forward from the current frame |
| **Clear Prompts [C]** | Remove all prompts on the current frame |
| **Clear Propagated** | Delete all propagated masks |
| **Accept Propagated** | Export propagated masks to the dataset |
| **Refresh All Predictions** | Re-run SAM2 on every selected frame with prompts and re-export |

### Selected Frames tab

| Control | Action |
|---------|--------|
| **Select Frame [F]** | Add the current frame to selected frames |
| **Seek Only Selected Frames** | Navigate only through selected frames |
| **Auto-add Frames** | Bulk-add frames by random sample or fixed interval |

### Annotations tab

| Control | Action |
|---------|--------|
| **Label** | Text label applied to new annotations |
| **Pick Point** | Enter single-click point annotation mode |
| **Pick Polygon** | Enter multi-click polygon annotation mode |
| **Cancel** | Exit annotation mode |
| **Show Annotations [V]** | Toggle annotation overlay visibility |

### How it works

- **Single-frame prediction**: SAM2 uses your prompts (points) to segment the tongue in the current frame
- **Video propagation**: SAM2 tracks the mask forward frame-by-frame from the seed frame
- **Auto-stop**: Propagation stops when it reaches the maximum frame count or the end of video
- **Auto-export**: Masks are automatically exported to `labeled-data/` in VOC format as you annotate

### Tips

- Start with a **clear, well-lit frame** where the tongue is fully visible
- Use a **bounding box + 2-3 positive points** for best initial segmentation
- Add **negative points** if background regions are incorrectly included
- Review propagated frames — bad predictions early will propagate errors forward

### Model checkpoints

SAM2 will auto-download the model checkpoint on first use:

| Model Size   | Speed      | Quality    | Checkpoint Size |
|--------------|------------|------------|-----------------|
| `tiny`       | Fastest    | Good       | ~38 MB          |
| `small`      | Fast       | Better     | ~159 MB         |
| `base-plus`  | Moderate   | Excellent  | ~305 MB         |
| `large`      | Slow       | Best       | ~899 MB         |

Default: `small` (good balance for tongue segmentation)

Checkpoints are stored in `checkpoints/sam2/`

---

## Training

```bash
uv run tt-train                           # fresh training, 300 epochs, GPU auto-detected
uv run tt-train --epochs 500 --batch-size 8
```

If a ROI is defined in `labeled-data/export.json` for the referenced video(s), the network input size is set automatically from the ROI dimensions.
Override with `--img-h` / `--img-w` if you want to resize the crop before feeding it to the network.

**Checkpoints** are written to `checkpoints/`:

| File               | Contents                                      |
|--------------------|-----------------------------------------------|
| `best.pth`         | Lowest validation loss so far                 |
| `last.pth`         | End of most recent epoch (safe resume point)  |
| `train_log.jsonl`  | Per-epoch loss / IoU / LR for plotting        |

### Resume training

```bash
# Continue exactly where you left off (same LR schedule, same epoch counter):
uv run tt-train --resume checkpoints/last.pth

# Add more labeled frames to SegmentationClass/, then fine-tune from the best model.
# The dataset is re-scanned automatically. LR is reset to lr×0.1 to avoid
# catastrophic forgetting of what the model already learned.
uv run tt-train --resume checkpoints/best.pth --new-labels --epochs 200
```

The train/val split is seeded (`--seed 42` by default) so that adding new labels
never reshuffles frames that are already in the training set.

### Key hyperparameters

| Flag              | Default                        | Notes                               |
|-------------------|--------------------------------|-------------------------------------|
| `--epochs`        | 300                            |                                     |
| `--batch-size`    | 4                              | Increase if VRAM allows             |
| `--lr`            | 1e-3                           | AdamW, cosine-annealed to 1e-6      |
| `--img-h/--img-w` | ROI size if set, else 384/512  | Must be divisible by 32             |
| `--val-fraction`  | 0.2                            | Fraction of labeled frames held out |
| `--seed`          | 42                             | Fixes train/val split — keep stable |

### Loss

Combined BCE + Dice (50/50 split). Dice handles the class imbalance from small tongue regions; BCE provides stable gradients early in training.

### Data augmentation (training only)

- Affine: shift ±8 %, scale ±15 %, rotate ±15°
- Elastic transform + grid distortion
- Random brightness / contrast, hue / saturation / value
- Gaussian blur (3–7 px) and Gaussian noise
- Coarse dropout — hole size scales with crop dimensions

---

## Inference

```bash
# Overlay segmentation on the full video (ROI applied automatically from export.json):
uv run tt-infer video.mp4 --overlay predictions/overlay.mp4

# Save per-frame masks for offline analysis (format chosen by file extension):
uv run tt-infer video.mp4 --save-masks masks.parquet   # COCO-RLE + stats, streamed (long videos)
uv run tt-infer video.mp4 --save-masks masks.npz       # packed bits, buffered in RAM
uv run tt-infer video.mp4 --save-masks masks.bin        # packed bits, streamed to disk

# Both at once:
uv run tt-infer video.mp4 --overlay predictions/overlay.mp4 --save-masks masks.parquet

# Use a specific checkpoint or threshold:
uv run tt-infer video.mp4 --save-masks masks.npz --checkpoint checkpoints/last.pth --threshold 0.4

# Disable ROI and run on the full frame:
uv run tt-infer video.mp4 --save-masks masks.npz --no-roi

# Point to a different export.json:
uv run tt-infer video.mp4 --save-masks masks.npz --export-json /other/path/export.json
```

**Outputs:**

| Output (from `--save-masks <ext>`) | Content |
|------------------------------------|---------|
| `overlay.mp4` (`--overlay`)        | Full frame with red tongue overlay (ROI region marked with a border if active) |
| `masks.parquet`                    | One COCO-RLE mask per frame **plus** per-frame stats (area, bbox, centroid, connected-component count, circularity, mean confidence); streamed, RAM-bounded — **recommended for long videos** |
| `masks.npz`                        | Packed-bits binary masks for all frames, buffered in RAM (≤1 GiB) |
| `masks.bin`                        | Packed-bits binary masks streamed to disk + a `.json` sidecar |

Masks are stored at ROI size; the image size used at inference is read from the checkpoint so it always matches training.

### Working with saved masks

The format is picked from the `--save-masks` file extension. All three store the
same binary masks; they differ in layout and what extra metadata they carry.

**`.parquet` — COCO-RLE + per-frame stats (recommended).** Each row is one frame:
the mask as standard COCO run-length encoding (`pycocotools`) plus derived columns
(`area`, `bbox_*`, `cx/cy`, `num_components`, `circularity`, `confidence_mean`).
Written in a streaming, RAM-bounded fashion, so it scales to millions of frames,
and the stats let you flag/filter frames without decoding every mask.

```python
import pyarrow.parquet as pq
import numpy as np
from pycocotools import mask as coco

pf = pq.ParquetFile('masks.parquet')
meta = {k.decode(): v.decode() for k, v in (pf.schema_arrow.metadata or {}).items()}
H, W = int(meta['mask_h']), int(meta['mask_w'])   # roi/fps also live here

df = pf.read().to_pandas()                 # one row per frame
row = df[df.area > 0].iloc[0]              # first frame with a tongue
m = coco.decode({'size': [H, W], 'counts': row.counts})   # (H, W) uint8 0/1
```

Coordinates and masks are in ROI space; add the ROI offset (`meta['roi']`) to map
back to the full frame. See **`examples/read_masks.py`** for a small `MaskReader`
helper (`segment(row)`, `show(row)`, `save(row)`) that decodes a mask and renders
the source frame in grayscale with the tongue overlaid in pink.

**`.npz` / `.bin` — packed bits.** `np.packbits` (8 pixels/byte) + zlib; ~50–200×
smaller than raw arrays, lossless, with fast random access. `.npz` buffers in RAM
(≤1 GiB); `.bin` streams to disk with a `.json` sidecar.

```python
import numpy as np
data = np.load('masks.npz')
masks = np.unpackbits(data['packed_masks']).reshape(tuple(data['shape']))  # (frames, h, w)
frame_mask = masks[i]                                    # binary mask (0 or 1)
roi = data['roi'].item() if data['roi'].size > 0 else None
fps = float(data['fps'])
```

**Example scripts:** `examples/read_masks.py` (`.parquet`) and `examples/load_masks.py` (`.npz`).

---

## Project structure

```
tongue_tracking/
├── __init__.py
├── download.py     # tt-download: fetch sessions from AIND data infrastructure
├── extract.py      # tt-extract: dump labeled frames from video to disk
├── unet.py         # U-Net architecture (~31 M parameters)
├── dataset.py      # TongueSegDataset + albumentations pipeline
├── train.py        # tt-train: training loop with resume support
├── infer.py        # tt-infer: video overlay + mask export
├── transcode.py    # tt-transcode: batch transcode AVI/MKV to H.264 MP4
├── sam2_model.py   # SAM2 predictor wrapper for video segmentation
└── label/          # tt-label: PySide6 annotation tool with SAM2 integration
    ├── app.py      # MainWindow and UI construction
    ├── app_model.py # AppModel: global state, sessions, SAM2 predictor, persistence
    ├── canvas.py   # AnnotationCanvas: QGraphicsScene with overlay rendering
    ├── dataset.py  # DatasetStore: all labeled-data/ I/O
    ├── io.py
    ├── models.py   # Pydantic data models (CropROI, SAM2FrameState, Annotation)
    ├── session.py  # VideoSession: per-video domain state with signals
    ├── tools.py    # Mouse interaction tools (Strategy pattern)
    ├── video.py    # VideoManager: cv2.VideoCapture with LRU cache
    └── worker.py   # BatchWorker: background thread for SAM2 inference and export

labeled-data/       # VOC 1.1 dataset (see above)
  export.json       # per-video ROIs (rois key) + frame index/annotation data
checkpoints/        # saved model weights + training log
  ├── unet/         # U-Net checkpoints
  ├── unetpp/       # U-Net++ checkpoints
  └── sam2/         # SAM2 model checkpoints (auto-downloaded)
predictions/        # inference outputs
```

---

## Recommended workflow

**Quick start with SAM2:**

```bash
# 1. Label frames interactively with SAM2 (includes ROI selection)
uv run tt-label
# - Enable SAM2 in the SAM2 tab, provide prompts, propagate across frames
# - Masks are auto-exported to labeled-data/

# 2. Train U-Net on SAM2-generated labels
uv run tt-train --epochs 300

# 4. Check predictions
uv run tt-infer video.mp4 --overlay predictions/overlay.mp4

# 4. Refine with more SAM2 labels if needed
uv run tt-label
uv run tt-train --resume checkpoints/best.pth --new-labels --epochs 200
```

**Traditional workflow (manual labeling):**

```bash
# 1. Extract frames (once)
uv run tt-extract

# 2. Define ROI and create labels (use tt-label for ROI selection)
uv run tt-label

# 3. Train
uv run tt-train --epochs 300

# 4. Check predictions
uv run tt-infer video.mp4 --overlay predictions/overlay.mp4

# 5. Add more labels, then fine-tune
uv run tt-train --resume checkpoints/best.pth --new-labels --epochs 200
```

---

## Adding more labels

**Option 1: SAM2-assisted (recommended)**

```bash
uv run tt-label               # Open annotation tool
# Enable SAM2 mode, annotate frames, propagate, export
uv run tt-train --resume checkpoints/best.pth --new-labels --epochs 200
```

**Option 2: Manual annotation**

1. Open the video in your annotation tool and export new masks to `labeled-data/SegmentationClass/` (RGB PNG, tongue = `#FA3253`, background = `#000000`) and `labeled-data/SegmentationObject/`.
2. Add the corresponding frame names to `labeled-data/ImageSets/Segmentation/default.txt`.
3. Extract the new frames: `uv run tt-extract` (skips existing ones).
4. Fine-tune: `uv run tt-train --resume checkpoints/best.pth --new-labels`.

---

## Running inference with different architectures

`tt-infer` reads `cfg["model"]` from the checkpoint and calls `build_model` — works transparently for both architectures.

To compare the two:

  uv run tt-infer cropped.mp4 --checkpoint checkpoints/unet/best.pth   --overlay predictions/unet.mp4
  uv run tt-infer cropped.mp4 --checkpoint checkpoints/unetpp/best.pth --overlay predictions/unetpp.mp4
