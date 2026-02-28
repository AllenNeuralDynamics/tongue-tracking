"""
Extract labeled frames from videos into labeled-data/JPEGImages/
to complete the VOC Segmentation 1.1 dataset structure.

Reads export.json (written by tt-label) to find which video each frame
came from and at what index, so it works with multi-video datasets
automatically.

Usage:
    uv run tt-extract
    uv run tt-extract --dataset labeled-data

After running, the dataset will be ready for U-Net training with paired
images in JPEGImages/ and masks in SegmentationClass/.
"""

import json
from pathlib import Path

import cv2

from .roi import crop_to_roi, ensure_landscape
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


def extract_frames(dataset_dir: Path) -> None:
    export_json = dataset_dir / "export.json"
    if not export_json.exists():
        raise FileNotFoundError(
            f"export.json not found in {dataset_dir}. Run tt-label export first."
        )

    data = json.loads(export_json.read_text(encoding="utf-8"))
    frames = data.get("frames", {})
    if not frames:
        print("No frames in export.json — nothing to extract.")
        return

    rois = data.get("rois", {})

    output_dir = dataset_dir / "JPEGImages"
    output_dir.mkdir(exist_ok=True)

    mask_dir = dataset_dir / "SegmentationClass"
    n_with_mask = sum(
        1 for fid in frames if (mask_dir / f"{fid}.png").exists()
    )

    # Group frames by video for efficient extraction (one VideoCapture per video)
    by_video: dict[str, list[tuple[str, int]]] = {}
    for frame_id, meta in frames.items():
        video_path = meta["video"]
        frame_idx = meta["frame_index"]
        by_video.setdefault(video_path, []).append((frame_id, frame_idx))

    print(f"Dataset: {dataset_dir}")
    print(f"  {len(frames)} frames from {len(by_video)} video(s)")
    print(f"  {n_with_mask} frames with segmentation masks\n")

    extracted = 0
    skipped = 0
    errors = 0

    for video_path, frame_list in by_video.items():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"WARNING: Cannot open video {video_path}, skipping {len(frame_list)} frames")
            errors += len(frame_list)
            continue

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(
            f"  {Path(video_path).name}: {total} frames  "
            f"({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
            f"{cap.get(cv2.CAP_PROP_FPS):.0f}fps)"
        )

        roi = rois.get(video_path)

        # Sort by frame index for sequential access (better I/O pattern)
        for frame_id, frame_idx in sorted(frame_list, key=lambda x: x[1]):
            out_path = output_dir / f"{frame_id}.jpg"
            if out_path.exists():
                skipped += 1
                continue

            if frame_idx >= total:
                print(
                    f"    WARNING: {frame_id} (idx {frame_idx}) exceeds video length, skipping"
                )
                errors += 1
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                print(f"    WARNING: could not read {frame_id} (idx {frame_idx}), skipping")
                errors += 1
                continue

            if roi is not None:
                frame = crop_to_roi(frame, roi)
            frame = ensure_landscape(frame)

            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            extracted += 1

        cap.release()

    print(f"\nDone. Extracted: {extracted}  Already present: {skipped}  Errors: {errors}")
    print("\nDataset summary:")
    print(f"  JPEGImages/        : {len(list(output_dir.glob('*.jpg')))} images")
    print(f"  SegmentationClass/ : {len(list(mask_dir.glob('*.png')))} masks")
    print(f"\nUsable image/mask pairs for U-Net training: {n_with_mask}")


class ExtractSettings(BaseSettings):
    """Settings for tt-extract. Can be stored in ``tt-extract.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-extract.toml")

    dataset: str = Field("labeled-data", description="Dataset directory")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            CliSettingsSource(settings_cls, cli_parse_args=True),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        extract_frames(dataset_dir=Path(self.dataset))


def main() -> None:
    CliApp.run(ExtractSettings)


if __name__ == "__main__":
    main()
