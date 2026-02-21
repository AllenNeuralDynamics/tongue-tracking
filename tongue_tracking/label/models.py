from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class CropROI(BaseModel):
    x: int
    y: int
    w: int
    h: int


class SubsamplingConfig(BaseModel):
    mode: Literal["every_n", "custom"] = "every_n"
    every_n: int = 1
    custom_indices: list[int] = []


class CategoryDef(BaseModel):
    id: int
    name: str
    supercategory: str = ""


class VideoSettings(BaseModel):
    video_path: str
    output_dir: str
    crop_roi: CropROI | None = None
    subsampling: SubsamplingConfig = SubsamplingConfig()
    categories: list[CategoryDef] = []


# COCO annotation types

class COCOMaskAnnotation(BaseModel):
    id: int
    image_id: int
    category_id: int
    segmentation: list[list[float]]
    bbox: list[float]
    area: float
    iscrowd: int = 0


class COCORectAnnotation(BaseModel):
    id: int
    image_id: int
    category_id: int
    segmentation: list[list[float]] = []
    bbox: list[float]
    area: float
    iscrowd: int = 0


class COCOPointAnnotation(BaseModel):
    id: int
    image_id: int
    category_id: int
    keypoints: list[float]  # [x, y, visibility]
    num_keypoints: int = 1


class FrameAnnotations(BaseModel):
    frame_index: int
    masks: list[COCOMaskAnnotation] = []
    rects: list[COCORectAnnotation] = []
    points: list[COCOPointAnnotation] = []


class COCOImage(BaseModel):
    id: int
    file_name: str
    width: int
    height: int
    frame_index: int


class COCODataset(BaseModel):
    images: list[COCOImage] = []
    annotations: list[COCOMaskAnnotation | COCORectAnnotation | COCOPointAnnotation] = []
    categories: list[CategoryDef] = []


class PolygonInProgress(BaseModel):
    vertices: list[tuple[float, float]] = []
    category_id: int = 1


class RectInProgress(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float
    category_id: int = 1


class SAM2FrameState(BaseModel):
    """SAM2 state for a specific frame."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    box: list[float] | None = None  # [x0, y0, x1, y1]
    pos_points: list[tuple[float, float]] = []  # Positive points
    neg_points: list[tuple[float, float]] = []  # Negative points
    current_mask: object | None = None  # Current mask (numpy array)


class SAM3FrameState(BaseModel):
    """SAM3 state for a specific frame."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    text_prompt: str = "There is a tongue in the image I want you to identify"
    box: list[float] | None = None  # [x0, y0, x1, y1]
    pos_points: list[tuple[float, float]] = []  # Positive points
    neg_points: list[tuple[float, float]] = []  # Negative points
    current_mask: object | None = None  # Current mask (numpy array)


class AppState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    open_videos: list[VideoSettings] = []
    active_video_index: int | None = None
    subsampled_indices: list[int] = []
    current_frame_pos: int = 0          # index into subsampled_indices or label_stack
    annotations: dict[str, dict[int, FrameAnnotations]] = {}  # video_path → frame_idx → anns
    label_stack: dict[str, list[int]] = {}  # video_path → list of frame indices marked for labeling
    browse_mode: bool = True  # True = browse all frames, False = navigate labeled frames only
    tool: Literal["polygon", "rect", "point"] = "polygon"
    active_category_id: int = 1
    selected_annotation_id: int | None = None
    polygon_wip: PolygonInProgress | None = None
    rect_wip: RectInProgress | None = None
    mouse_pos: tuple[float, float] = (0.0, 0.0)
    ctrl_pressed: bool = False  # Track Ctrl key state for mouse events
    next_ann_id: int = 1
    undo_stack: list[dict[int, FrameAnnotations]] = []  # per-frame snapshot stack (keyed by frame_idx)
    
    # SAM2 state - PER FRAME
    sam2_mode: bool = False  # Toggle SAM2 workflow
    sam2_frame_states: dict[str, dict[int, SAM2FrameState]] = {}  # video_path → frame_idx → SAM2FrameState
    sam2_predictor: object | None = None  # SAM2Predictor instance
    
    # SAM3 state - PER FRAME
    sam3_mode: bool = False  # Toggle SAM3 workflow
    sam3_frame_states: dict[str, dict[int, SAM3FrameState]] = {}  # video_path → frame_idx → SAM3FrameState
    sam3_predictor: object | None = None  # SAM3Predictor instance
    
    # SAM visualization controls
    show_sam_points: bool = True  # Show/hide SAM points
    show_sam_masks: bool = True  # Show/hide SAM masks
    sam_mask_alpha: float = 0.4  # Mask opacity (0.0-1.0)
