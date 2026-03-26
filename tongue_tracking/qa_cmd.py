"""Standalone ``tt-qa`` command — run QA on a VOC-format dataset.

Reads mask PNGs from ``SegmentationClass/``, computes per-frame and
temporal QA stats, updates ``export.json`` in-place, and prints flagged
frames to stdout.

Usage
-----
  uv run tt-qa predictions/
  uv run tt-qa predictions/ --area-delta-threshold 0.3
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliPositionalArg,
    CliSettingsSource,
    PydanticBaseSettingsSource,
)

from .qa import (
    DEFAULT_THRESHOLDS,
    flag_frames,
    frame_stats,
    qa_summary,
    temporal_stats,
)


class QASettings(BaseSettings):
    """Settings for tt-qa."""

    dataset: CliPositionalArg[str] = Field(description="VOC dataset directory")
    area_delta_threshold: float = Field(
        DEFAULT_THRESHOLDS["area_delta"],
        description="Flag frames with area change exceeding this fraction",
    )
    centroid_delta_threshold: float = Field(
        DEFAULT_THRESHOLDS["centroid_delta"],
        description="Flag frames with centroid jump exceeding this many pixels",
    )
    confidence_threshold: float = Field(
        DEFAULT_THRESHOLDS["confidence_mean"],
        description="Flag frames with mean confidence below this value",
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
            return (init_settings,)
        return (
            CliSettingsSource(settings_cls, cli_parse_args=True, cli_kebab_case=True),
        )

    def cli_cmd(self) -> None:
        dataset_dir = Path(self.dataset)
        seg_dir = dataset_dir / "SegmentationClass"
        export_json = dataset_dir / "export.json"

        if not seg_dir.exists():
            print(f"Error: {seg_dir} not found")
            return

        # Load export.json to get frame ordering
        if not export_json.exists():
            print(f"Error: {export_json} not found")
            return

        export_data = json.loads(export_json.read_text(encoding="utf-8"))
        frames = export_data.get("frames", {})

        # Sort frame IDs by frame_index for temporal coherence
        sorted_ids = sorted(
            frames.keys(), key=lambda fid: frames[fid].get("frame_index", 0)
        )

        thresholds = {
            "area_delta": self.area_delta_threshold,
            "centroid_delta": self.centroid_delta_threshold,
            "confidence_mean": self.confidence_threshold,
        }

        # Compute per-frame stats from mask PNGs
        stats_list: list[dict] = []
        masks: list[np.ndarray] = []
        for fid in sorted_ids:
            mask_path = seg_dir / f"{fid}.png"
            if mask_path.exists():
                mask_rgb = np.array(Image.open(mask_path))
                mask = np.any(mask_rgb > 0, axis=-1).astype(np.uint8)
            else:
                mask = np.zeros((1, 1), dtype=np.uint8)
            masks.append(mask)
            stats_list.append(frame_stats(mask))

        temporal_stats(stats_list, masks=masks)
        flag_frames(stats_list, thresholds)

        # Update export.json in-place, preserving gt_iou from inference
        for fid, s in zip(sorted_ids, stats_list):
            old_qa = frames[fid].get("qa", {})
            if "gt_iou" in old_qa:
                s["gt_iou"] = old_qa["gt_iou"]
            frames[fid]["qa"] = s

        export_data["qa"] = qa_summary(stats_list, sorted_ids, thresholds)
        tmp = export_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(export_data, indent=2), encoding="utf-8")
        os.replace(tmp, export_json)

        # Print summary
        summary = export_data["qa"]
        print(
            f"QA: {summary['total_frames']} frames, {summary['flagged_count']} flagged"
        )
        if summary["flagged_frames"]:
            for fid in summary["flagged_frames"]:
                flags = frames[fid]["qa"].get("flags", [])
                idx = frames[fid].get("frame_index", "?")
                print(f"  {fid} (frame {idx}): {', '.join(flags)}")


def main():
    CliApp.run(QASettings)


if __name__ == "__main__":
    main()
