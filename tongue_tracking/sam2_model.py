"""
SAM2 model wrapper for video segmentation using Hugging Face transformers.

Provides a simplified interface for:
- Loading SAM2 checkpoints from Hugging Face
- Single-frame prediction with prompts (box, positive/negative points)
- Video propagation with quality monitoring
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

# Hugging Face transformers imports
try:
    from transformers import Sam2Processor, Sam2Model
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False
    Sam2Processor = None
    Sam2Model = None


# Model configurations (Hugging Face Hub IDs)
MODEL_CONFIGS = {
    "tiny": "facebook/sam2-hiera-tiny",
    "small": "facebook/sam2-hiera-small",
    "base-plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}


class SAM2Predictor:
    """Wrapper around Hugging Face SAM2 for video segmentation."""
    
    def __init__(
        self,
        model_size: str = "small",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: Optional[Path] = None,  # Unused, kept for API compatibility
    ):
        """
        Initialize SAM2 predictor using Hugging Face transformers.
        
        Args:
            model_size: Model size ("tiny", "small", "base-plus", "large")
            device: Device to run inference on
            checkpoint_dir: Unused (models come from Hugging Face Hub)
        """
        if not SAM2_AVAILABLE:
            raise ImportError(
                "transformers is not installed. Install with: pip install transformers"
            )
        
        if model_size not in MODEL_CONFIGS:
            raise ValueError(
                f"Invalid model_size '{model_size}'. "
                f"Choose from: {list(MODEL_CONFIGS.keys())}"
            )
        
        self.device = device
        self.model_size = model_size
        model_id = MODEL_CONFIGS[model_size]
        
        # Get HF token from environment if available
        hf_token = os.environ.get("HF_TOKEN")
        
        # Load processor and model from Hugging Face Hub
        print("\n" + "="*60)
        print(f"DOWNLOADING SAM2 MODEL: {model_size}")
        print(f"Model ID: {model_id}")
        print("This may take a few minutes on first run...")
        print("="*60 + "\n")
        
        try:
            print("Step 1/2: Loading processor...")
            self.processor = Sam2Processor.from_pretrained(
                model_id,
                token=hf_token,
            )
            print("✓ Processor loaded\n")
            
            print(f"Step 2/2: Loading model to {device}...")
            print("(This is the large download - please wait...)")
            self.model = Sam2Model.from_pretrained(
                model_id,
                token=hf_token,
            ).to(device)
            self.model.eval()
            print("✓ Model loaded\n")
        except Exception as e:
            print(f"\n✗ ERROR loading model: {e}\n")
            if "gated" in str(e).lower() or "access" in str(e).lower():
                print(
                    "Note: SAM2 models may require authentication.\n"
                    "Set HF_TOKEN environment variable with your Hugging Face token.\n"
                    "Get a token at: https://huggingface.co/settings/tokens"
                )
            raise
        
        print("="*60)
        print(f"✓ SAM2 MODEL READY: {model_size} on {device}")
        print("="*60 + "\n")
        
        # State
        self.video_path: Optional[Path] = None
        self.video_frames: list[np.ndarray] = []
        self.total_frames: int = 0
    
    def init_video(self, video_path: Path) -> None:
        """
        Initialize SAM2 for a new video (lazy loading - frames loaded on demand).
        
        Args:
            video_path: Path to video file
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Suppress FFmpeg threading warnings (the "async_lock" assertion)
        os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'threads;1'
        
        # Get total frame count without loading all frames
        cap = cv2.VideoCapture(str(video_path))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        self.video_path = video_path
        self.video_frames = []  # Will load frames on-demand
        
        print(f"✓ Initialized video: {video_path.name} ({self.total_frames} frames, lazy loading)")
    
    def _load_frame(self, frame_idx: int) -> np.ndarray:
        """Load a specific frame from video file."""
        cap = cv2.VideoCapture(str(self.video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError(f"Failed to read frame {frame_idx}")
        
        # Convert BGR to RGB
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    def predict_frame(
        self,
        frame_idx: int,
        box: Optional[np.ndarray] = None,
        pos_points: Optional[np.ndarray] = None,
        neg_points: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Predict mask for a single frame with prompts.
        
        Args:
            frame_idx: Frame index to predict
            box: Bounding box [x0, y0, x1, y1] shape (4,) or (1, 4)
            pos_points: Positive points, shape (N, 2) where each row is [x, y]
            neg_points: Negative points, shape (M, 2) where each row is [x, y]
            
        Returns:
            Binary mask as uint8 array (H, W) with values 0 or 1
        """
        if frame_idx >= self.total_frames:
            raise ValueError(
                f"Frame index {frame_idx} out of range (0-{self.total_frames-1})"
            )
        
        # Load frame on-demand
        frame_rgb = self._load_frame(frame_idx)
        image = Image.fromarray(frame_rgb)
        
        # Prepare prompts for SAM2
        input_boxes = None
        input_points = None
        input_labels = None
        
        if box is not None:
            # Box format: SAM2 expects [batch, boxes, coordinates] = 3 levels
            input_boxes = [[box.reshape(-1).tolist()]]
        
        # Combine positive and negative points
        if pos_points is not None or neg_points is not None:
            points = []
            labels = []
            
            if pos_points is not None and len(pos_points) > 0:
                points.extend(pos_points.tolist())
                labels.extend([1] * len(pos_points))
            
            if neg_points is not None and len(neg_points) > 0:
                points.extend(neg_points.tolist())
                labels.extend([0] * len(neg_points))
            
            if points:
                # SAM2 expects 4 levels: [batch, object, points, coordinates]
                input_points = [[points]]
                input_labels = [[labels]]
        
        # Process inputs
        inputs = self.processor(
            image,
            input_boxes=input_boxes,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        )
        
        # Move tensors to device
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                  for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get the mask - directly use the output without post-processing
        # outputs.pred_masks shape: (batch, num_queries, height, width)
        pred_masks = outputs.pred_masks.cpu()
        
        # Extract first batch and first query
        mask_tensor = pred_masks[0, 0]
        
        # Apply sigmoid and threshold
        mask_probs = torch.sigmoid(mask_tensor).numpy()
        
        # Ensure it's 2D - take first channel if multi-channel
        if mask_probs.ndim == 3:
            mask_probs = mask_probs[0]
        elif mask_probs.ndim != 2:
            mask_probs = mask_probs.squeeze()
        
        # Resize mask to original image size if needed
        h, w = image.size[1], image.size[0]  # PIL Image is (width, height)
        if mask_probs.shape != (h, w):
            mask_probs = cv2.resize(mask_probs, (w, h), interpolation=cv2.INTER_LINEAR)
        
        mask = (mask_probs > 0.5).astype(np.uint8)
        
        return mask
    
    def propagate_forward(
        self,
        start_frame: int,
        max_frames: int = 100,
        quality_threshold: float = 0.75,
        smoothing_window: int = 3,
    ) -> list[tuple[int, np.ndarray, float]]:
        """
        Propagate mask forward from start_frame with quality monitoring.
        
        Note: This is a simplified implementation that re-runs SAM2 on each frame
        using the previous mask to generate box prompts. For true video tracking,
        use the official SAM2 video predictor.
        
        Stops when:
        - Quality (smoothed IoU) drops below threshold
        - Reached max_frames
        - Reached end of video
        
        Args:
            start_frame: Frame index to start propagation from
            max_frames: Maximum number of frames to propagate
            quality_threshold: Stop if smoothed IoU < this value
            smoothing_window: Window size for IoU smoothing
            
        Returns:
            List of (frame_idx, mask, quality_score) tuples
        """
        results = []
        prev_mask = None
        iou_history = []
        
        print(f"Note: Propagation re-runs SAM2 per frame (not true video tracking)")
        print(f"Starting propagation from frame {start_frame}...")
        
        for offset in range(max_frames):
            frame_idx = start_frame + offset
            
            if frame_idx >= self.total_frames:
                break
            
            # For the first frame, we need prompts (should already be set)
            # For subsequent frames, generate box from previous mask
            if prev_mask is not None:
                # Get bounding box from previous mask
                ys, xs = np.where(prev_mask > 0)
                if len(xs) == 0:
                    print(f"Lost object at frame {frame_idx}")
                    break
                
                x0, y0 = xs.min(), ys.min()
                x1, y1 = xs.max(), ys.max()
                box = np.array([[x0, y0, x1, y1]], dtype=np.float32)
                
                try:
                    mask = self.predict_frame(frame_idx, box=box)
                except Exception as e:
                    print(f"Prediction failed at frame {frame_idx}: {e}")
                    break
            else:
                # First frame - should already have a mask
                # Skip for now, user should provide it
                print(f"Warning: No previous mask for frame {frame_idx}, skipping")
                continue
            
            # Calculate quality metrics
            if prev_mask is not None:
                iou = _compute_iou(prev_mask, mask)
                iou_history.append(iou)
                
                # Compute smoothed IoU
                recent_ious = iou_history[-smoothing_window:]
                smoothed_iou = sum(recent_ious) / len(recent_ious)
                
                # Check stopping criteria
                if (smoothed_iou < quality_threshold and 
                    len(iou_history) >= smoothing_window):
                    print(
                        f"Stopping propagation at frame {frame_idx}: "
                        f"quality {smoothed_iou:.3f} < {quality_threshold}"
                    )
                    break
            else:
                smoothed_iou = 1.0
            
            results.append((frame_idx, mask, smoothed_iou))
            prev_mask = mask
        
        print(f"✓ Propagated {len(results)} frames (start frame {start_frame})")
        return results
    
    def reset_video_state(self) -> None:
        """Reset video state."""
        pass  # No persistent state in HuggingFace version
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.video_frames = []


def _compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute Intersection over Union between two binary masks."""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    
    if union == 0:
        return 0.0
    
    return float(intersection) / float(union)
