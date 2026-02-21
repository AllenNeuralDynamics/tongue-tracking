# Tongue Tracking

Binary segmentation of tongue in high-speed video using a U-Net trained on hand-labeled frames.

## Setup

```bash
uv sync
```

This installs all dependencies including PyTorch with CUDA 12.6 support (requires an NVIDIA GPU with driver ≥ 525 and CUDA ≥ 12.6).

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

**Source video:** `cropped.mp4` — 720×540 px, 240 fps, ~14 500 frames.

### Extract frames

Frames referenced in `default.txt` are extracted once and cached in `JPEGImages/`. Re-running skips already-extracted frames.

```bash
uv run tt-extract                         # uses cropped.mp4 + labeled-data/ by default
uv run tt-extract --video path/to/video.mp4 --dataset path/to/dataset
```

---

## ROI selection (recommended before training)

When the tongue occupies only a small part of the frame, training and inference on the full 720×540 image wastes compute and makes learning harder. `tt-roi` lets you draw a fixed-size crop window over a random labeled frame and saves it to `roi.json`. Every subsequent step — training and inference — picks that file up automatically.

```bash
uv run tt-roi                  # opens a window, default 64×64 crop
uv run tt-roi --size 128 96    # custom width × height
```

**Controls in the selection window:**

| Key / action | Effect |
|---|---|
| Mouse move | Positions the candidate crop box (white outline) |
| `Enter` / `Space` | Saves the current position to `roi.json` and updates the red tint — window stays open so you can keep refining |
| `R` | Loads a different random labeled image (confirmed ROI tint persists) |
| `Q` / `Esc` | Closes the window — the last confirmed ROI remains saved |

The existing mask is shown as a coloured overlay so you can center the box precisely on the tongue.

Once `roi.json` exists:

- `tt-train` reads the ROI dimensions and uses them as the network input size (no manual `--img-h/--img-w` needed).
- `tt-infer` crops every frame to the ROI before running the model, and — for video output — composites the prediction back into the full frame with a border marking the region.
- Delete `roi.json` to revert to full-frame mode.

---

## SAM2-Assisted Labeling

For quick annotation of new videos, use SAM2 (Segment Anything Model 2) to automatically segment and track the tongue across multiple frames with minimal manual input.

### Quick Start

```bash
uv run tt-label    # Open the annotation tool
```

Then:

1. **Navigate to a clear frame** showing the tongue
2. **Click "SAM2" button** in the toolbar to enable SAM2 mode
3. **Provide prompts** to segment the tongue:
   - **First drag**: Automatically creates bounding box around tongue
   - **Click**: Add positive point (GREEN dot) on tongue interior
     - You'll see notification: "Added positive point (green)"
   - **Ctrl+click**: Add negative point (RED dot) on background
     - **Hold Control key** THEN click (don't release Control)
     - You'll see notification: "Added negative point (red)"
     - Check console for "CTRL KEY DOWN" message if not working
   - **Click existing point**: Remove it
   - **Segmentation runs automatically** after each prompt change
4. **Refine** by adding/removing prompts (inference updates in real-time)
5. **Click "Propagate Forward"** to automatically track across frames
   - Set max frames (default: 100)
   - Set quality threshold (default: 0.75) — stops when IoU drops below
6. **Review propagated masks** in SAM2 tab
7. **Click "Export All to labeled-data/"** to add masks to VOC dataset
8. **Train U-Net** on the new data: `uv run tt-train`

### Configuration

To disable SAM2 (skip model loading at startup), add to `tt-label.toml`:

```toml
enable_sam2 = false
```

Or set environment variable:
```bash
export TT_LABEL_ENABLE_SAM2=false  # Linux/Mac
$env:TT_LABEL_ENABLE_SAM2="false"  # PowerShell
```

### How it works

- **Single-frame prediction**: SAM2 uses your prompts (box + points) to segment the tongue in the current frame
- **Video propagation**: SAM2 tracks the mask forward automatically, monitoring quality via frame-to-frame IoU
- **Auto-stop**: Propagation stops when:
  - Quality (3-frame moving average IoU) drops below threshold
  - Reached maximum frame count
  - Reached end of video
- **VOC export**: Masks are automatically converted to the VOC format expected by `tt-train`

### Tips

- Start with a **clear, well-lit frame** where the tongue is fully visible
- Use **box + 2-3 positive points** for best initial segmentation
- Add **negative points** if background regions are incorrectly included
- **Lower quality threshold** (e.g., 0.6) to propagate through challenging frames
- **Higher quality threshold** (e.g., 0.85) to ensure only high-confidence masks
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

## SAM3-Assisted Labeling (Text-Based Prompting)

SAM3 extends SAM2 with **text-based prompting** for automatic segmentation using natural language descriptions. Perfect for quickly annotating tongue regions without manual box drawing.

### Prerequisites

⚠️ **SAM3 is a gated model** - you need to request access:

1. **Request Access**: Visit https://huggingface.co/facebook/sam3 and click "Request Access"
2. **Wait for Approval**: Usually granted within a few hours
3. **Create Token**: Get a HuggingFace token at https://huggingface.co/settings/tokens
4. **Set Environment Variable**:
   ```bash
   # PowerShell (Windows)
   $env:HF_TOKEN="your_token_here"
   
   # Bash (Linux/Mac)
   export HF_TOKEN=your_token_here
   ```
5. **Enable in Config**: Add to `tt-label.toml`:
   ```toml
   enable_sam3 = true
   ```

### Quick Start

```bash
uv run tt-label    # Open the annotation tool
```

Then:

1. **Navigate to a frame** showing the tongue
2. **Click "SAM3" button** in the toolbar to enable SAM3 mode
3. **Use text prompts** to segment:
   - **Default prompt**: "There is a tongue in the image I want you to identify"
   - **Edit text** in the input field — inference runs automatically after each change
   - **Optional box**: Draw bounding box to constrain the search region (auto-runs inference)
4. **Review the mask** (shown in cyan/blue overlay)
5. **Click "Accept"** to convert the mask to a polygon annotation
6. **Click "Clear"** to reset prompts and try again

### Configuration

SAM3 is **disabled by default** (requires access approval). To enable after getting access:

**Add to `tt-label.toml`:**
```toml
enable_sam3 = true
```

**Or set environment variable:**
```bash
export TT_LABEL_ENABLE_SAM3=true  # Linux/Mac
$env:TT_LABEL_ENABLE_SAM3="true"  # PowerShell
```

To disable SAM3 again:

```toml
enable_sam3 = false
```

### How it works

- **Text-based segmentation**: SAM3 uses Promptable Concept Segmentation (PCS) to find ALL instances of the concept described in the text prompt
- **Optional visual constraints**: Add a bounding box to constrain the search region
- **Auto-inference**: Segmentation runs automatically after text changes or box drawing
- **Single mask output**: Multiple detected instances are merged into one mask (use "Run SAM3" repeatedly if you need separate instances)

### Tips

- **Clear descriptions** work best: "tongue", "pink muscle", "oral structure"
- **Add context** if needed: "There is a tongue in the image I want you to identify"
- **Use boxes** to exclude similar objects: draw a box around the tongue to prevent detecting similar textures elsewhere
- **Start simple**: Begin with just "tongue" — add details only if results are poor
- **Accept good masks quickly**: Click "Accept" as soon as you see a good result to save time

### Model details

SAM3 auto-downloads from Hugging Face on first use:

| Model    | Size     | Features                          | Access      |
|----------|----------|-----------------------------------|-------------|
| `sam3`   | ~1.5 GB  | Text + visual prompts, PCS mode   | Gated (requires approval) |

**Note**: SAM3 requires `transformers>=4.50.0` with SAM3 support. The model checkpoint is larger than SAM2 but provides more flexible prompting.

**Troubleshooting**:
- If you see "401 Client Error" or "gated repo", you need to request access (see Prerequisites above)
- If you see "Cannot find SAM3Model", update transformers: `uv sync`
- Token not working? Make sure it has "Read access to contents of all public gated repos you can access" permission

---

## Training

```bash
uv run tt-train                           # fresh training, 300 epochs, GPU auto-detected
uv run tt-train --epochs 500 --batch-size 8
```

If `roi.json` exists the network input size is set automatically from the ROI dimensions.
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
# Overlay segmentation on the full video (ROI applied automatically):
uv run tt-infer --video cropped.mp4

# Save binary mask PNGs for every frame in JPEGImages/:
uv run tt-infer --frames

# Both at once:
uv run tt-infer --video cropped.mp4 --frames

# Use a specific checkpoint or threshold:
uv run tt-infer --checkpoint checkpoints/last.pth --threshold 0.4

# Ignore roi.json and run on the full frame:
uv run tt-infer --video cropped.mp4 --no-roi
```

**Outputs:**

| Path                        | Content                                        |
|-----------------------------|------------------------------------------------|
| `predictions/overlay.mp4`   | Full frame with red tongue overlay (ROI region marked with a border if active) |
| `predictions/masks/*.png`   | Binary mask PNGs at ROI size (0 = background, 255 = tongue) |

The image size used at inference is read from the checkpoint so it always matches training.

---

## Project structure

```
tongue_tracking/
├── __init__.py
├── extract.py      # tt-extract: dump labeled frames from video to disk
├── roi.py          # tt-roi: interactive ROI picker; load_roi/crop_to_roi utilities
├── unet.py         # U-Net architecture (~31 M parameters)
├── dataset.py      # TongueSegDataset + albumentations pipeline
├── train.py        # tt-train: training loop with resume support
├── infer.py        # tt-infer: video overlay + mask export
├── sam2_model.py   # SAM2 predictor wrapper for video segmentation
├── sam2_export.py  # SAM2 mask export to VOC format
└── label/          # tt-label: NiceGUI annotation tool with SAM2 integration
    ├── app.py
    ├── canvas.py
    ├── config.py
    ├── io.py
    ├── models.py
    └── video.py

roi.json            # saved ROI (created by tt-roi, auto-read by train + infer)
labeled-data/       # VOC 1.1 dataset (see above)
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
# 1. Pick a ROI centered on the tongue
uv run tt-roi --size 64 64

# 2. Label frames interactively with SAM2
uv run tt-label
# - Click SAM2 button, provide prompts, propagate across frames
# - Export to labeled-data/

# 3. Train U-Net on SAM2-generated labels
uv run tt-train --epochs 300

# 4. Check predictions
uv run tt-infer --video cropped.mp4 --frames

# 5. Refine with more SAM2 labels if needed
uv run tt-label
uv run tt-train --resume checkpoints/best.pth --new-labels --epochs 200
```

**Traditional workflow (manual labeling):**

```bash
# 1. Extract frames (once)
uv run tt-extract

# 2. Pick a ROI centered on the tongue
uv run tt-roi --size 64 64

# 3. Train
uv run tt-train --epochs 300

# 4. Check predictions
uv run tt-infer --video cropped.mp4 --frames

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

 infer.py:
  - Reads cfg["model"] from the checkpoint and calls build_model — works transparently for both architectures

  To compare the two:
  uv run tt-train --model unet   --epochs 300   # → checkpoints/unet/
  uv run tt-train --model unetpp --epochs 300   # → checkpoints/unetpp/

  uv run tt-infer --checkpoint checkpoints/unet/best.pth   --video cropped.mp4 --output-video predictions/unet.mp4
  uv run tt-infer --checkpoint checkpoints/unetpp/best.pth --video cropped.mp4 --output-video predictions/unetpp.mp4