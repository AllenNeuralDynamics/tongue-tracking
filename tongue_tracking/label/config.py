"""LabelConfig — pydantic-settings configuration for tt-label.

Priority (highest → lowest):
  CLI args  →  env vars  →  .env file  →  TOML config file  →  defaults

Config file search order (first match wins):
  1. Path given by --config-file <path> CLI arg or TT_LABEL_CONFIG_FILE env var
  2. ./tt-label.toml  (working directory)
  3. ~/.tt-label.toml (home directory)

Example tt-label.toml:
    port = 8088
    host = "127.0.0.1"
    default_output_dir = "C:/Data/labeled"
    every_n_frames = 5
    default_categories = ["tongue", "palate"]

Example .env:
    TT_LABEL_PORT=8088
    TT_LABEL_HOST=0.0.0.0
    TT_LABEL_EVERY_N_FRAMES=10

CLI examples:
    tt-label --port 9000
    tt-label --host 0.0.0.0 --every-n-frames 5
    tt-label --config-file ~/lab/tt-label.toml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class LabelConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="TT_LABEL_",
        env_nested_delimiter="__",
    )

    # Server
    port: int = Field(8088, description="HTTP port to serve the GUI on")
    host: str = Field("127.0.0.1", description="Host to bind the server to")

    # Annotation defaults
    default_output_dir: Path | None = Field(
        None, description="Default output directory proposed in the open-video dialog"
    )
    every_n_frames: int = Field(
        1, ge=1, description="Default frame subsampling rate (every N frames)"
    )
    default_categories: list[str] = Field(
        ["tongue"], description="Default category names (IDs assigned 1, 2, …)"
    )
    video_root: Path | None = Field(
        None, description="Root directory to scan for video files"
    )
    label_root: Path | None = Field(
        None, description="Root directory for annotation outputs (mirrors video_root structure)"
    )
    
    # SAM2 configuration
    enable_sam2: bool = Field(
        True, description="Enable SAM2 segmentation model (set to false to skip loading)"
    )
    
    # SAM3 configuration
    enable_sam3: bool = Field(
        True, description="Enable SAM3 segmentation model with text prompts (requires HuggingFace access approval - see README)"
    )

    # Config file (used only during source construction — see below)
    config_file: Path | None = Field(
        None, description="Path to a TOML config file (overrides auto-discovery)"
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        # Pre-parse --config-file early so we can load the right TOML source.
        # CliSettingsSource will parse it again properly as a typed field.
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument("--config-file", default=None)
        known, _ = pre.parse_known_args(sys.argv[1:])

        toml_source: TomlConfigSettingsSource | None = None
        if known.config_file:
            p = Path(known.config_file)
            if p.exists():
                toml_source = TomlConfigSettingsSource(settings_cls, toml_file=p)
        else:
            for candidate in (Path("tt-label.toml"), Path.home() / ".tt-label.toml"):
                if candidate.exists():
                    toml_source = TomlConfigSettingsSource(settings_cls, toml_file=candidate)
                    break

        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            CliSettingsSource(settings_cls, cli_parse_args=True),
            env_settings,
            dotenv_settings,
        ]
        if toml_source is not None:
            sources.append(toml_source)
        sources.append(file_secret_settings)
        return tuple(sources)

    def save_to_toml(self, path: Path) -> None:
        """Persist mutable settings to a TOML file (atomic write)."""
        import os
        import tomli_w

        data: dict = {}
        if self.video_root is not None:
            data["video_root"] = str(self.video_root)
        if self.label_root is not None:
            data["label_root"] = str(self.label_root)
        data["port"] = self.port
        data["host"] = self.host
        data["every_n_frames"] = self.every_n_frames
        data["default_categories"] = self.default_categories

        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(tomli_w.dumps(data).encode())
        os.replace(tmp, path)
