"""
SAM3 model wrapper for image segmentation using Hugging Face transformers.

Provides a simplified interface for:
- Loading SAM3 checkpoints from Hugging Face
- Single-frame prediction with text and/or visual prompts (box, positive/negative points)
- Promptable Concept Segmentation (PCS) with text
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
    from transformers import Sam3Processor, Sam3Model
    SAM3_AVAILABLE = True
except ImportError:
    SAM3_AVAILABLE = False
    Sam3Processor = None
    Sam3Model = None


class SAM3Predictor:
    """Wrapper around Hugging Face SAM3 for image segmentation with text prompts."""
    
    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: Optional[Path] = None,  # Unused, kept for API compatibility
    ):
        """
        Initialize SAM3 predictor using Hugging Face transformers.
        
        Args:
            device: Device to run inference on
            checkpoint_dir: Unused (models come from Hugging Face Hub)
        """
        if not SAM3_AVAILABLE:
            raise ImportError(
                "transformers with SAM3 support is not installed. "
                "Install with: pip install transformers>=4.50.0"
            )
        
        self.device = device
        model_id = "facebook/sam3"
        
        # Get HF token from environment if available
        hf_token = os.environ.get("HF_TOKEN")
        
        # Load processor and model from Hugging Face Hub
        print("\n" + "="*60)
        print("DOWNLOADING SAM3 MODEL")
        print(f"Model ID: {model_id}")
        print("This may take a few minutes on first run...")
        print("="*60 + "\n")
        
        try:
            print("Step 1/2: Loading processor...")
            self.processor = Sam3Processor.from_pretrained(
                model_id,
                token=hf_token,
            )
            print("✓ Processor loaded\n")
            
            print(f"Step 2/2: Loading model to {device}...")
            print("(This is the large download - please wait...)")
            self.model = Sam3Model.from_pretrained(
                model_id,
                token=hf_token,
            ).to(device)
            self.model.eval()
            print("✓ Model loaded\n")
        except Exception as e:
            print(f"\n✗ ERROR loading model: {e}\n")
            if "gated" in str(e).lower() or "access" in str(e).lower():
                print("\n" + "="*60)
                print("⚠️  SAM3 ACCESS REQUIRED")
                print("="*60)
                print("SAM3 is a gated model. To use it:")
                print("")
                print("1. Request access at: https://huggingface.co/facebook/sam3")
                print("   (Click 'Request Access' and wait for approval)")
                print("")
                print("2. Create a HuggingFace token:")
                print("   https://huggingface.co/settings/tokens")
                print("")
                print("3. Set the token as environment variable:")
                print("   $env:HF_TOKEN=\"your_token_here\"  (PowerShell)")
                print("   export HF_TOKEN=your_token_here    (Linux/Mac)")
                print("")
                print("4. Enable SAM3 in tt-label.toml:")
                print("   enable_sam3 = true")
                print("="*60 + "\n")
            raise
        
        print("="*60)
        print(f"✓ SAM3 MODEL READY on {device}")
        print("="*60 + "\n")
        
        # State
        self.video_path: Optional[Path] = None
        self.total_frames: int = 0
    
    def init_video(self, video_path: Path) -> None:
        """
        Initialize SAM3 for a new video (lazy loading - frames loaded on demand).
        
        Args:
            video_path: Path to video file
        """
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Suppress FFmpeg threading warnings
        os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'threads;1'
        
        # Get total frame count without loading all frames
        cap = cv2.VideoCapture(str(video_path))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        self.video_path = video_path
        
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
        text_prompt: Optional[str] = None,
        box: Optional[np.ndarray] = None,
        pos_points: Optional[np.ndarray] = None,
        neg_points: Optional[np.ndarray] = None,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Predict mask for a single frame with text and/or visual prompts.
        
        SAM3 supports:
        - Text prompts alone: text="tongue"
        - Visual prompts alone: box and/or points
        - Combined prompts: text + box + points
        
        Args:
            frame_idx: Frame index to predict
            text_prompt: Text description of concept to segment (e.g., "tongue")
            box: Bounding box [x0, y0, x1, y1] shape (4,) or (1, 4)
            pos_points: Positive points, shape (N, 2) where each row is [x, y]
            neg_points: Negative points, shape (M, 2) where each row is [x, y]
            threshold: Confidence threshold for instance detection
            mask_threshold: Threshold for mask binarization
            
        Returns:
            Binary mask as uint8 array (H, W) with values 0 or 1
            
        Note:
            If text_prompt is provided, SAM3 will find ALL instances of that concept.
            This method returns a single merged mask. For multiple instances, use
            predict_frame_multi_instance().
        """
        if frame_idx >= self.total_frames:
            raise ValueError(
                f"Frame index {frame_idx} out of range (0-{self.total_frames-1})"
            )
        
        # Load frame on-demand
        frame_rgb = self._load_frame(frame_idx)
        image = Image.fromarray(frame_rgb)
        
        # Prepare prompts for SAM3
        input_boxes = None
        input_boxes_labels = None
        input_points = None
        input_labels = None
        
        # SAM3 uses input_boxes and input_boxes_labels (not nested like SAM2)
        if box is not None:
            # Box format: [[x0, y0, x1, y1]]
            input_boxes = [[box.reshape(-1).tolist()]]
            input_boxes_labels = [[1]]  # 1 = positive box
        
        # Points: Combine positive and negative points
        # Format: [[[x1, y1], [x2, y2], ...]]
        # Labels: [[1, 1, ..., 0, 0, ...]] (1=positive, 0=negative)
        if pos_points is not None or neg_points is not None:
            points_list = []
            labels_list = []
            
            if pos_points is not None and len(pos_points) > 0:
                for pt in pos_points:
                    points_list.append([float(pt[0]), float(pt[1])])
                    labels_list.append(1)  # Positive
            
            if neg_points is not None and len(neg_points) > 0:
                for pt in neg_points:
                    points_list.append([float(pt[0]), float(pt[1])])
                    labels_list.append(0)  # Negative
            
            if points_list:
                input_points = [[points_list]]
                input_labels = [[labels_list]]
        
        # Process inputs
        inputs = self.processor(
            images=image,
            text=text_prompt,
            input_boxes=input_boxes,
            input_boxes_labels=input_boxes_labels,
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
        
        # Post-process using SAM3's built-in post-processing
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist()
        )[0]  # Get first image results
        
        # results contains: masks (bool tensor), boxes, scores
        # Merge all detected instances into a single mask
        if len(results["masks"]) > 0:
            # Combine all masks with logical OR
            merged_mask = results["masks"].any(dim=0).cpu().numpy().astype(np.uint8)
        else:
            # No instances detected
            h, w = image.size[1], image.size[0]
            merged_mask = np.zeros((h, w), dtype=np.uint8)
        
        return merged_mask
    
    def predict_frame_multi_instance(
        self,
        frame_idx: int,
        text_prompt: Optional[str] = None,
        box: Optional[np.ndarray] = None,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
    ) -> tuple[list[np.ndarray], list[float]]:
        """
        Predict multiple instance masks for a single frame.
        
        Returns each detected instance as a separate mask with its confidence score.
        
        Args:
            frame_idx: Frame index to predict
            text_prompt: Text description of concept to segment
            box: Optional bounding box to constrain search
            threshold: Confidence threshold for instance detection
            mask_threshold: Threshold for mask binarization
            
        Returns:
            Tuple of (list of masks, list of scores)
            Each mask is a binary uint8 array (H, W)
        """
        if frame_idx >= self.total_frames:
            raise ValueError(
                f"Frame index {frame_idx} out of range (0-{self.total_frames-1})"
            )
        
        # Load frame on-demand
        frame_rgb = self._load_frame(frame_idx)
        image = Image.fromarray(frame_rgb)
        
        # Prepare prompts
        input_boxes = None
        input_boxes_labels = None
        
        if box is not None:
            input_boxes = [[box.reshape(-1).tolist()]]
            input_boxes_labels = [[1]]
        
        # Process inputs
        inputs = self.processor(
            images=image,
            text=text_prompt,
            input_boxes=input_boxes,
            input_boxes_labels=input_boxes_labels,
            return_tensors="pt",
        )
        
        # Move to device
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                  for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist()
        )[0]
        
        # Convert masks to list of numpy arrays
        masks = [mask.cpu().numpy().astype(np.uint8) for mask in results["masks"]]
        scores = results["scores"].cpu().numpy().tolist()
        
        return masks, scores
    
    def reset_video_state(self) -> None:
        """Reset video state."""
        pass  # No persistent state needed
    
    def cleanup(self) -> None:
        """Clean up resources."""
        pass


def _compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute Intersection over Union between two binary masks."""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    
    if union == 0:
        return 0.0
    
    return float(intersection) / float(union)
