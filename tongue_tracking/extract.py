"""
Extract labeled frames from videos into labeled-data/JPEGImages/
to complete the VOC Segmentation 1.1 dataset structure.

Reads export.json (written by tt-label) to find which video each frame
came from and at what index, so it works with multi-video datasets
automatically.

Also reads tt-label workspace selections and, by default, exports selected
frames that do not yet have masks as explicit negative examples with
all-black masks.

Usage:
    uv run tt-extract
    uv run tt-extract --dataset labeled-data
    uv run tt-extract --skip-empty-selected

After running, the dataset will be ready for U-Net training with paired
images in JPEGImages/ and masks in SegmentationClass/.
"""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliImplicitFlag,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from .frame_id import make_frame_id
from .video_seek import build_frame_index, seek_to_frame


def _normalize_path(path: str) -> str:
    return str(Path(path).resolve()).replace("\\", "/").lower()


def _merge_selected_frames(
    data: dict,
    workspace_path: Path,
) -> tuple[dict[str, dict], set[str], int]:
    """Merge selected_frames from workspace into export.json frame metadata."""
    frames = dict(data.get("frames", {}))
    added_selected_ids: set[str] = set()
    added = 0

    if not workspace_path.exists():
        return frames, added_selected_ids, added

    ws = json.loads(workspace_path.read_text(encoding="utf-8"))
    selected = ws.get("selected_frames", ws.get("label_stack", {}))
    if not isinstance(selected, dict):
        return frames, added_selected_ids, added

    canonical_by_norm: dict[str, str] = {}
    for meta in frames.values():
        vp = meta.get("video")
        if isinstance(vp, str):
            canonical_by_norm[_normalize_path(vp)] = vp

    for video_path, values in selected.items():
        if not isinstance(video_path, str) or not isinstance(values, list):
            continue

        norm = _normalize_path(video_path)
        canonical_video = canonical_by_norm.get(norm, video_path)
        canonical_by_norm.setdefault(norm, canonical_video)

        for raw_idx in values:
            try:
                frame_idx = int(raw_idx)
            except (TypeError, ValueError):
                continue
            if frame_idx < 0:
                continue

            frame_id = make_frame_id(frame_idx, canonical_video)
            if frame_id in frames:
                continue

            frames[frame_id] = {
                "video": canonical_video,
                "frame_index": frame_idx,
            }
            added_selected_ids.add(frame_id)
            added += 1

    return frames, added_selected_ids, added


def _write_black_mask(mask_path: Path, seg_obj_path: Path, h: int, w: int) -> None:
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    Image.fromarray(mask_rgb).save(mask_path)
    shutil.copy(mask_path, seg_obj_path)


def _refresh_default_file(dataset_dir: Path) -> int:
    image_dir = dataset_dir / "JPEGImages"
    mask_dir = dataset_dir / "SegmentationClass"
    ids = sorted(
        {p.stem for p in image_dir.glob("*.jpg")}
        & {p.stem for p in mask_dir.glob("*.png")}
    )

    default_file = dataset_dir / "ImageSets" / "Segmentation" / "default.txt"
    default_file.parent.mkdir(parents=True, exist_ok=True)
    default_file.write_text("".join(f"{fid}\n" for fid in ids), encoding="utf-8")
    return len(ids)


def extract_frames(
    dataset_dir: Path,
    workspace_path: Path,
    skip_empty_selected: bool,
) -> None:
    export_json = dataset_dir / "export.json"
    if not export_json.exists():
        raise FileNotFoundError(
            f"export.json not found in {dataset_dir}. Run tt-label export first."
        )

    data = json.loads(export_json.read_text(encoding="utf-8"))
    original_frames = data.get("frames", {})
    frames, added_selected_ids, added_selected = _merge_selected_frames(
        data,
        workspace_path,
    )
    if not frames:
        print("No frames in export.json — nothing to extract.")
        return

    output_dir = dataset_dir / "JPEGImages"
    output_dir.mkdir(exist_ok=True)

    mask_dir = dataset_dir / "SegmentationClass"
    mask_dir.mkdir(exist_ok=True)
    seg_obj_dir = dataset_dir / "SegmentationObject"
    seg_obj_dir.mkdir(exist_ok=True)

    n_with_mask = sum(1 for fid in frames if (mask_dir / f"{fid}.png").exists())

    # Group frames by video for efficient extraction (one VideoCapture per video)
    by_video: dict[str, list[tuple[str, int]]] = {}
    for frame_id, meta in frames.items():
        video_path = meta["video"]
        frame_idx = meta["frame_index"]
        by_video.setdefault(video_path, []).append((frame_id, frame_idx))

    print(f"Dataset: {dataset_dir}")
    print(f"  {len(frames)} frames from {len(by_video)} video(s)")
    print(f"  {n_with_mask} frames with segmentation masks\n")
    if added_selected:
        print(f"  + merged {added_selected} selected frame(s) from {workspace_path}")
        if skip_empty_selected:
            print("  + skip-empty-selected enabled\n")
        else:
            print("  + selected frames without masks will be exported as black masks\n")

    extracted = 0
    created_empty_masks = 0
    skipped_empty_selected_count = 0
    skipped = 0
    errors = 0
    final_frames = dict(frames)

    for video_path, frame_list in by_video.items():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(
                f"WARNING: Cannot open video {video_path}, skipping {len(frame_list)} frames"
            )
            errors += len(frame_list)
            continue

        # Parsed once per video for frame-exact seeking; n_samples is also more
        # reliable than CAP_PROP_FRAME_COUNT for the bounds check below.
        index = build_frame_index(video_path)
        total = (
            index.n_samples
            if index is not None
            else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        )
        print(
            f"  {Path(video_path).name}: {total} frames  "
            f"({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
            f"{cap.get(cv2.CAP_PROP_FPS):.0f}fps)"
        )

        # Sort by frame index for sequential access (better I/O pattern)
        for frame_id, frame_idx in sorted(frame_list, key=lambda x: x[1]):
            out_path = output_dir / f"{frame_id}.jpg"
            mask_path = mask_dir / f"{frame_id}.png"
            seg_obj_path = seg_obj_dir / f"{frame_id}.png"
            if frame_idx >= total:
                print(
                    f"    WARNING: {frame_id} (idx {frame_idx}) exceeds video length, skipping"
                )
                errors += 1
                continue

            need_image = not out_path.exists()
            need_mask = not mask_path.exists()

            if need_mask and skip_empty_selected and frame_id in added_selected_ids:
                # Caller requested only frames that already have masks.
                final_frames.pop(frame_id, None)
                skipped_empty_selected_count += 1
                continue

            if not need_image and not need_mask:
                skipped += 1
                continue

            seek_to_frame(cap, frame_idx, index)
            ret, frame = cap.read()
            if not ret:
                print(
                    f"    WARNING: could not read {frame_id} (idx {frame_idx}), skipping"
                )
                errors += 1
                continue

            if need_image:
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                extracted += 1

            if need_mask:
                h, w = frame.shape[:2]
                _write_black_mask(mask_path, seg_obj_path, h, w)
                created_empty_masks += 1

        cap.release()

    if final_frames != original_frames:
        data["frames"] = final_frames
        export_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    usable_pairs = _refresh_default_file(dataset_dir)

    print(
        "\nDone. "
        f"Extracted JPEGs: {extracted}  "
        f"Created empty masks: {created_empty_masks}  "
        f"Already present: {skipped}  "
        f"Skipped empty selected: {skipped_empty_selected_count}  "
        f"Errors: {errors}"
    )
    print("\nDataset summary:")
    print(f"  JPEGImages/        : {len(list(output_dir.glob('*.jpg')))} images")
    print(f"  SegmentationClass/ : {len(list(mask_dir.glob('*.png')))} masks")
    print(f"\nUsable image/mask pairs for U-Net training: {usable_pairs}")


class ExtractSettings(BaseSettings):
    """Settings for tt-extract. Can be stored in ``tt-extract.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-extract.toml")

    dataset: str = Field("labeled-data", description="Dataset directory")
    workspace: str = Field(
        "tt-label-workspace.json",
        description="Workspace file produced by tt-label",
    )
    skip_empty_selected: CliImplicitFlag[bool] = Field(
        False,
        description=(
            "Skip selected frames that do not already have a mask in "
            "SegmentationClass/."
        ),
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        if init_settings.init_kwargs:
            return (init_settings, TomlConfigSettingsSource(settings_cls))
        return (
            CliSettingsSource(settings_cls, cli_parse_args=True, cli_kebab_case=True),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        extract_frames(
            dataset_dir=Path(self.dataset),
            workspace_path=Path(self.workspace),
            skip_empty_selected=bool(self.skip_empty_selected),
        )


def main() -> None:
    CliApp.run(ExtractSettings)


if __name__ == "__main__":
    main()
