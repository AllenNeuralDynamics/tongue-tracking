#!/usr/bin/env python
"""Example: Load and use compressed binary masks from tt-infer.

Usage:
    python examples/load_masks.py masks.npz
"""

import sys
from pathlib import Path

import numpy as np


def load_masks(npz_path: Path) -> tuple[np.ndarray, dict]:
    """Load compressed binary masks.
    
    Args:
        npz_path: Path to the .npz file from tt-infer --save-masks
    
    Returns:
        masks: Binary mask array (frames, h, w) with dtype uint8 (0 or 1)
        metadata: Dict with 'roi' and 'fps'
    """
    data = np.load(npz_path)
    
    # Unpack compressed masks
    packed = data['packed_masks']
    shape = tuple(data['shape'])
    masks = np.unpackbits(packed).reshape(shape).astype(np.uint8)
    
    # Extract metadata
    roi_array = data['roi']
    roi = roi_array.item() if roi_array.size > 0 else None
    fps = float(data['fps'])
    
    metadata = {'roi': roi, 'fps': fps}
    
    return masks, metadata


def main():
    if len(sys.argv) < 2:
        print("Usage: python load_masks.py masks.npz")
        sys.exit(1)
    
    npz_path = Path(sys.argv[1])
    if not npz_path.exists():
        print(f"Error: File not found: {npz_path}")
        sys.exit(1)
    
    # Load masks
    masks, metadata = load_masks(npz_path)
    
    print(f"Loaded masks from: {npz_path}")
    print(f"Shape: {masks.shape} (frames, height, width)")
    print(f"Total frames: {masks.shape[0]}")
    print(f"Mask size: {masks.shape[1]}×{masks.shape[2]} px")
    print(f"FPS: {metadata['fps']}")
    
    if metadata['roi']:
        roi = metadata['roi']
        print(f"ROI: x={roi['x']}, y={roi['y']}, {roi['w']}×{roi['h']} px")
    else:
        print("ROI: Full frame")
    
    # Example: Get mask for specific frame
    frame_idx = 100
    if frame_idx < masks.shape[0]:
        frame_mask = masks[frame_idx]
        num_pixels = np.sum(frame_mask)
        total_pixels = frame_mask.size
        coverage = 100 * num_pixels / total_pixels
        print(f"\nFrame {frame_idx}:")
        print(f"  Mask pixels: {num_pixels}/{total_pixels} ({coverage:.1f}%)")
    
    # Example: Calculate average coverage across all frames
    avg_coverage = 100 * np.mean(masks)
    print(f"\nAverage mask coverage: {avg_coverage:.2f}%")
    
    # Example: Find frames with tongue detected (any pixel > 0)
    frames_with_tongue = np.where(np.any(masks > 0, axis=(1, 2)))[0]
    print(f"Frames with tongue detected: {len(frames_with_tongue)}/{masks.shape[0]}")


if __name__ == "__main__":
    main()
