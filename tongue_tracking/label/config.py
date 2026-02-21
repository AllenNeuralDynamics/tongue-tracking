"""LabelConfig — configuration for tt-label (PySide6 edition).

Priority: CLI args → env vars → TOML file → defaults.

Config file search:
  1. --config-file <path> CLI arg / TT_LABEL_CONFIG_FILE env var
  2. ./tt-label.toml
  3. ~/.tt-label.toml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

import tomli_w


class LabelConfig:
    """Flat configuration object populated from TOML + env + CLI."""

    def __init__(
        self,
        every_n_frames: int = 1,
        default_categories: Optional[list[str]] = None,
        video_root: Optional[Path] = None,
        label_root: Optional[Path] = None,
        default_output_dir: Optional[Path] = None,
        enable_sam2: bool = True,
        enable_sam3: bool = False,
        config_file: Optional[Path] = None,
    ) -> None:
        self.every_n_frames = every_n_frames
        self.default_categories: list[str] = default_categories or ["tongue"]
        self.video_root = video_root
        self.label_root = label_root
        self.default_output_dir = default_output_dir
        self.enable_sam2 = enable_sam2
        self.enable_sam3 = enable_sam3
        self.config_file = config_file

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_args(cls, argv: Optional[list[str]] = None) -> "LabelConfig":
        """Build config from CLI args + env vars + TOML file."""
        p = argparse.ArgumentParser(description="tt-label annotation tool", add_help=False)
        p.add_argument("--config-file", default=None)
        p.add_argument("--every-n-frames", type=int, default=None)
        p.add_argument("--video-root", default=None)
        p.add_argument("--label-root", default=None)
        p.add_argument("--default-output-dir", default=None)
        p.add_argument("--enable-sam2", action=argparse.BooleanOptionalAction, default=None)
        p.add_argument("--enable-sam3", action=argparse.BooleanOptionalAction, default=None)
        args, _ = p.parse_known_args(argv if argv is not None else sys.argv[1:])

        # Defaults
        cfg = cls()

        # TOML file
        cf = args.config_file or os.environ.get("TT_LABEL_CONFIG_FILE")
        toml_path: Optional[Path] = None
        if cf:
            toml_path = Path(cf)
        else:
            for candidate in (Path("tt-label.toml"), Path.home() / ".tt-label.toml"):
                if candidate.exists():
                    toml_path = candidate
                    break
        if toml_path and toml_path.exists():
            data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            cfg._apply_dict(data)

        # Env vars
        env_map = {
            "TT_LABEL_EVERY_N_FRAMES": ("every_n_frames", int),
            "TT_LABEL_VIDEO_ROOT": ("video_root", Path),
            "TT_LABEL_LABEL_ROOT": ("label_root", Path),
            "TT_LABEL_DEFAULT_OUTPUT_DIR": ("default_output_dir", Path),
            "TT_LABEL_ENABLE_SAM2": (
                "enable_sam2",
                lambda v: v.lower() not in ("0", "false", "no"),
            ),
            "TT_LABEL_ENABLE_SAM3": (
                "enable_sam3",
                lambda v: v.lower() not in ("0", "false", "no"),
            ),
        }
        for env_key, (attr, conv) in env_map.items():
            val = os.environ.get(env_key)
            if val is not None:
                setattr(cfg, attr, conv(val))

        # CLI args (highest priority)
        if args.every_n_frames is not None:
            cfg.every_n_frames = args.every_n_frames
        if args.video_root is not None:
            cfg.video_root = Path(args.video_root)
        if args.label_root is not None:
            cfg.label_root = Path(args.label_root)
        if args.default_output_dir is not None:
            cfg.default_output_dir = Path(args.default_output_dir)
        if args.enable_sam2 is not None:
            cfg.enable_sam2 = args.enable_sam2
        if args.enable_sam3 is not None:
            cfg.enable_sam3 = args.enable_sam3

        cfg.config_file = toml_path
        return cfg

    def _apply_dict(self, data: dict) -> None:
        if "every_n_frames" in data:
            self.every_n_frames = int(data["every_n_frames"])
        if "default_categories" in data:
            self.default_categories = list(data["default_categories"])
        if "video_root" in data:
            self.video_root = Path(data["video_root"])
        if "label_root" in data:
            self.label_root = Path(data["label_root"])
        if "default_output_dir" in data:
            self.default_output_dir = Path(data["default_output_dir"])
        if "enable_sam2" in data:
            self.enable_sam2 = bool(data["enable_sam2"])
        if "enable_sam3" in data:
            self.enable_sam3 = bool(data["enable_sam3"])

    def save_to_toml(self, path: Path) -> None:
        """Persist mutable settings to a TOML file (atomic write)."""
        data: dict = {}
        if self.video_root is not None:
            data["video_root"] = str(self.video_root)
        if self.label_root is not None:
            data["label_root"] = str(self.label_root)
        data["every_n_frames"] = self.every_n_frames
        data["default_categories"] = self.default_categories
        data["enable_sam2"] = self.enable_sam2
        data["enable_sam3"] = self.enable_sam3

        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(tomli_w.dumps(data).encode())
        import os as _os
        _os.replace(tmp, path)
