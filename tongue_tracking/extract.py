"""
Extract labeled frames from a video into labeled-data/JPEGImages/
to complete the VOC Segmentation 1.1 dataset structure.

Usage:
    uv run tt-extract [--video VIDEO] [--dataset DATASET] [--split SPLIT]

After running, the dataset will be ready for U-Net training with paired
images in JPEGImages/ and masks in SegmentationClass/.
"""

from pathlib import Path

import cv2
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


def extract_frames(
    video_path: Path,
    dataset_dir: Path,
    split: str = "default",
) -> None:
    image_sets_file = dataset_dir / "ImageSets" / "Segmentation" / f"{split}.txt"
    if not image_sets_file.exists():
        raise FileNotFoundError(f"ImageSets file not found: {image_sets_file}")

    frame_names = [
        line.strip()
        for line in image_sets_file.read_text().splitlines()
        if line.strip()
    ]

    output_dir = dataset_dir / "JPEGImages"
    output_dir.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(
        f"Video: {total_frames} frames  ({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
        f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {cap.get(cv2.CAP_PROP_FPS):.0f}fps)"
    )
    print(f"Extracting {len(frame_names)} frames → {output_dir}")

    mask_dir = dataset_dir / "SegmentationClass"
    n_with_mask = sum(1 for name in frame_names if (mask_dir / f"{name}.png").exists())
    print(f"Frames with segmentation masks: {n_with_mask}/{len(frame_names)}\n")

    extracted = 0
    skipped = 0

    for frame_name in frame_names:
        out_path = output_dir / f"{frame_name}.jpg"
        if out_path.exists():
            skipped += 1
            continue

        frame_idx = int(frame_name.split("_")[1])

        if frame_idx >= total_frames:
            print(
                f"  WARNING: {frame_name} (idx {frame_idx}) exceeds video length, skipping"
            )
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"  WARNING: could not read {frame_name} (idx {frame_idx}), skipping")
            continue

        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        extracted += 1

    cap.release()

    print(f"Done. Extracted: {extracted}  Already present (skipped): {skipped}")
    print(f"\nDataset summary:")
    print(f"  JPEGImages/        : {len(list(output_dir.glob('*.jpg')))} images")
    print(f"  SegmentationClass/ : {len(list(mask_dir.glob('*.png')))} masks")
    print(f"\nUsable image/mask pairs for U-Net training: {n_with_mask}")


class ExtractSettings(BaseSettings):
    """Settings for tt-extract. Can be stored in ``tt-extract.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-extract.toml")

    video: str = Field("cropped.mp4", description="Input video file")
    dataset: str = Field("labeled-data", description="Dataset directory")
    split: str = Field("default", description="Dataset split name")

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
        extract_frames(
            video_path=Path(self.video),
            dataset_dir=Path(self.dataset),
            split=self.split,
        )


def main() -> None:
    CliApp.run(ExtractSettings)


if __name__ == "__main__":
    main()
