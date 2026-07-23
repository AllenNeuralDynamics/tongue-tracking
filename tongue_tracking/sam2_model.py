"""
SAM2 video model wrapper for segmentation using Hugging Face transformers.

Uses Sam2VideoModel with streaming inference sessions for:
- Single-frame interactive prediction with prompts (box, positive/negative points)
- Video propagation with temporal memory (true tracking across frames)
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from PIL import Image

from .video_seek import build_frame_index, seek_to_frame

# Hugging Face transformers imports
try:
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False
    Sam2VideoModel = None
    Sam2VideoProcessor = None


# Model configurations (Hugging Face Hub IDs)
MODEL_CONFIGS = {
    "tiny": "facebook/sam2-hiera-tiny",
    "small": "facebook/sam2-hiera-small",
    "base-plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}


class SAM2Predictor:
    """Wrapper around Hugging Face SAM2 Video Model for segmentation."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        ),
        checkpoint_dir: Optional[Path] = None,  # Unused, kept for API compatibility
    ):
        if not SAM2_AVAILABLE:
            raise ImportError(
                "transformers is not installed. Install with: uv pip install transformers"
            )

        if model_size not in MODEL_CONFIGS:
            raise ValueError(
                f"Invalid model_size '{model_size}'. "
                f"Choose from: {list(MODEL_CONFIGS.keys())}"
            )

        self.device = device
        self.model_size = model_size
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model_id = MODEL_CONFIGS[model_size]

        print(f"\nLoading SAM2 video model: {model_size} ({model_id})")

        try:
            self.processor, self.model = self._load_model(model_id, device, self.dtype)
        except Exception as e:
            print(f"\n✗ ERROR loading model: {e}\n")
            if "gated" in str(e).lower() or "access" in str(e).lower():
                print(
                    "Note: SAM2 models may require authentication.\n"
                    "Set HF_TOKEN environment variable with your Hugging Face token.\n"
                    "Get a token at: https://huggingface.co/settings/tokens"
                )
            raise

        print(f"✓ SAM2 ready: {model_size} on {device}\n")

        # Video state
        self.video_path: Optional[Path] = None
        self._frame_index = None  # Mp4FrameIndex for frame-exact seeking
        self.total_frames: int = 0
        self.video_height: int = 0
        self.video_width: int = 0

    @staticmethod
    def _load_model(model_id: str, device: str, dtype: torch.dtype):
        """Load processor + model from local cache first, then HF Hub."""
        try:
            processor = Sam2VideoProcessor.from_pretrained(
                model_id, local_files_only=True
            )
            model = Sam2VideoModel.from_pretrained(
                model_id,
                local_files_only=True,
                torch_dtype=dtype,
            ).to(device)
            model.eval()
            return processor, model
        except OSError:
            pass  # Not cached yet — fall through to download

        hf_token = os.environ.get("HF_TOKEN")
        print("Downloading from Hugging Face Hub (first time only)...")
        processor = Sam2VideoProcessor.from_pretrained(model_id, token=hf_token)
        model = Sam2VideoModel.from_pretrained(
            model_id,
            token=hf_token,
            torch_dtype=dtype,
        ).to(device)
        model.eval()
        return processor, model

    def init_video(self, video_path: Path) -> None:
        """Initialize for a new video — reads dimensions and frame count."""
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "threads;1"

        cap = cv2.VideoCapture(str(video_path))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()

        self.video_path = video_path
        # Parse the moov once for frame-exact seeking (see video_seek). n_samples
        # is also more reliable than CAP_PROP_FRAME_COUNT on these files.
        self._frame_index = build_frame_index(video_path)
        if self._frame_index is not None:
            self.total_frames = self._frame_index.n_samples

        print(
            f"✓ Initialized video: {video_path.name} "
            f"({self.total_frames} frames, {self.video_width}x{self.video_height})"
        )

    def _create_session(self, *, video_storage_device: str | None = None):
        """Create a fresh streaming inference session."""
        return self.processor.init_video_session(
            video=None,
            inference_device=self.device,
            video_storage_device=video_storage_device or self.device,
            dtype=self.dtype,
        )

    def _preprocess_frame(self, frame_rgb: np.ndarray) -> torch.Tensor:
        """Preprocess an RGB frame for the model. Returns (3, 1024, 1024) tensor."""
        image = Image.fromarray(frame_rgb)
        result = self.processor(images=[image], return_tensors="pt")
        return result["pixel_values"][0]

    def _load_frame(self, frame_idx: int) -> np.ndarray:
        """Load a specific frame from video file as RGB."""
        cap = cv2.VideoCapture(str(self.video_path))
        seek_to_frame(cap, frame_idx, self._frame_index)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise ValueError(f"Failed to read frame {frame_idx}")

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _load_frames_sequential(
        self, start_idx: int, count: int
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_idx, rgb_array) for sequential frames using one VideoCapture."""
        cap = cv2.VideoCapture(str(self.video_path))
        seek_to_frame(cap, start_idx, self._frame_index)

        try:
            for offset in range(count):
                fi = start_idx + offset
                if fi >= self.total_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                yield fi, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()

    def predict_frame(
        self,
        frame_idx: int,
        box: Optional[np.ndarray] = None,
        pos_points: Optional[np.ndarray] = None,
        neg_points: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Predict mask for a single frame with prompts (no temporal memory).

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
                f"Frame index {frame_idx} out of range (0-{self.total_frames - 1})"
            )

        has_prompts = (
            box is not None
            or (pos_points is not None and len(pos_points) > 0)
            or (neg_points is not None and len(neg_points) > 0)
        )
        if not has_prompts:
            raise ValueError(
                "predict_frame requires at least one prompt (box or points)"
            )

        frame_rgb = self._load_frame(frame_idx)
        h, w = frame_rgb.shape[:2]
        pixel_values = self._preprocess_frame(frame_rgb)

        # Fresh session per interactive prediction (no temporal memory)
        session = self._create_session()

        # Build prompt kwargs for add_inputs_to_inference_session
        prompt_kwargs: dict = {}

        if box is not None:
            prompt_kwargs["input_boxes"] = [[[float(x) for x in box.reshape(-1)]]]

        if pos_points is not None or neg_points is not None:
            points: list[list[float]] = []
            labels: list[int] = []

            if pos_points is not None and len(pos_points) > 0:
                points.extend([float(x) for x in p] for p in pos_points)
                labels.extend([1] * len(pos_points))

            if neg_points is not None and len(neg_points) > 0:
                points.extend([float(x) for x in p] for p in neg_points)
                labels.extend([0] * len(neg_points))

            if points:
                prompt_kwargs["input_points"] = [[points]]
                prompt_kwargs["input_labels"] = [[labels]]

        # Add prompts to session (sets video_height/width via original_size)
        self.processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=[1],
            original_size=(h, w),
            **prompt_kwargs,
        )

        # Run model
        with torch.no_grad():
            output = self.model(inference_session=session, frame=pixel_values)

        # Post-process to original resolution
        masks = self.processor.post_process_masks(
            masks=[output.pred_masks],
            original_sizes=[[h, w]],
            binarize=True,
        )

        # masks[0] shape: (num_objects, 1, H, W) — extract first object
        return masks[0][0, 0].cpu().numpy().astype(np.uint8)

    def propagate_video(
        self,
        seed_frame_idx: int,
        seed_mask: np.ndarray,
        max_frames: int,
        on_frame: Callable[[int, np.ndarray, float], bool],
    ) -> None:
        """
        Propagate a seed mask forward using SAM2 temporal memory.

        Args:
            seed_frame_idx: Frame index of the seed mask
            seed_mask: Binary mask (H, W) uint8 for the seed frame
            max_frames: Maximum number of frames to propagate
            on_frame: Callback(fi, mask, score) → bool; return False to stop.
                      *score* is the model's object-presence confidence (0–1).
        """
        h, w = self.video_height, self.video_width

        # Create session with frames stored on CPU to save VRAM
        session = self._create_session(video_storage_device="cpu")

        # --- Seed frame: condition on the provided mask ---
        seed_rgb = self._load_frame(seed_frame_idx)
        seed_pixels = self._preprocess_frame(seed_rgb)

        # Set video dimensions and add mask conditioning
        session.video_height = h
        session.video_width = w

        mask_tensor = torch.from_numpy(seed_mask.astype(bool))
        self.processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=[1],
            input_masks=[mask_tensor],
        )

        # Run model on seed frame to populate memory
        with torch.no_grad():
            self.model(inference_session=session, frame=seed_pixels)

        # --- Propagation: iterate subsequent frames ---
        remaining = min(max_frames, self.total_frames - seed_frame_idx - 1)
        for fi, frame_rgb in self._load_frames_sequential(
            seed_frame_idx + 1, remaining
        ):
            pixel_values = self._preprocess_frame(frame_rgb)

            with torch.no_grad():
                output = self.model(inference_session=session, frame=pixel_values)

            masks = self.processor.post_process_masks(
                masks=[output.pred_masks],
                original_sizes=[[h, w]],
                binarize=True,
            )
            mask = masks[0][0, 0].cpu().numpy().astype(np.uint8)
            score = torch.sigmoid(output.object_score_logits[0, 0]).item()

            if not on_frame(fi, mask, score):
                break

    def reset_video_state(self) -> None:
        """Reset video state."""
        pass

    def cleanup(self) -> None:
        """Clean up resources."""
        pass
