"""Transcode behavior videos: apply gamma correction and compress to H.264.

Downloaded behavior videos have linear gamma, ``gbrp`` pixel format, and no
colorspace metadata.  This command applies the BT.709 colour-space conversion
from ``aind-behavior-video-transformation`` and compresses to H.264/MP4.

All settings can be stored in ``tt-transcode.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Example ``tt-transcode.toml``::

    input = ["side_camera_left.avi"]
    output_dir = "transcoded"
    crf = 18
    overwrite = false
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliPositionalArg,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

VIDEO_EXTENSIONS = {".avi", ".mkv"}

# Filter chain from aind-behavior-video-transformation.
# Works for both GBR planar and YUV sources.
_SETPARAMS = "setparams=color_primaries=bt709:color_trc=linear:colorspace=bt709"
_COLORSPACE_CHAIN = (
    "scale=out_color_matrix=bt709:out_range=full:sws_dither=none,"
    "format=yuv420p10le,"
    "colorspace=ispace=bt709:all=bt709:dither=none,"
    "scale=out_range=tv:sws_dither=none,"
    "format=yuv420p"
)


# ---------------------------------------------------------------------------
# ffprobe helper
# ---------------------------------------------------------------------------


def _probe_video(path: Path) -> dict[str, str | None]:
    """Probe *path* with ``ffprobe`` and return colour metadata.

    Returns a dict with at least ``color_trc`` (``None`` when the tag
    is absent or ``"unknown"``).
    """
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-show_streams",
        "-select_streams", "v:0",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video streams found in {path}")
    stream = streams[0]
    color_trc = stream.get("color_transfer")
    if color_trc in (None, "unknown"):
        color_trc = None
    return {"color_trc": color_trc}


# ---------------------------------------------------------------------------
# Core transcode function
# ---------------------------------------------------------------------------


def transcode_video(input_path: Path, output_path: Path, crf: int = 18) -> Path:
    """Transcode a single video with BT.709 colour-space conversion.

    The filter chain is auto-detected: if the source already carries
    ``color_trc`` metadata the ``setparams`` preamble is skipped.

    Returns *output_path* on success.
    """
    probe = _probe_video(input_path)

    if probe["color_trc"] is None:
        vf = f"{_SETPARAMS},{_COLORSPACE_CHAIN}"
    else:
        vf = _COLORSPACE_CHAIN

    cmd = [
        "ffmpeg",
        "-i", str(input_path),
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        "-y",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


# ---------------------------------------------------------------------------
# Settings model
# ---------------------------------------------------------------------------


class TranscodeSettings(BaseSettings):
    """Settings for ``tt-transcode``.  Can be stored in ``tt-transcode.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-transcode.toml")

    input: CliPositionalArg[list[str]] = Field(
        description="Video files or directories to transcode.",
    )
    output_dir: str | None = Field(
        None,
        description="Output directory.  Defaults to same directory as input.",
    )
    crf: int = Field(18, description="libx264 CRF quality (lower = better).")
    overwrite: bool = Field(False, description="Re-encode even if output exists.")
    jobs: int = Field(
        default_factory=lambda: max(1, (os.cpu_count() or 1) // 2),
        description="Number of parallel transcodes.  Defaults to half the CPU count.",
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
        return (
            CliSettingsSource(settings_cls, cli_parse_args=True),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        from rich.console import Console

        console = Console()

        # Check ffmpeg is available.
        try:
            subprocess.run(
                ["ffmpeg", "-version"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            raise SystemExit(
                "ffmpeg is not installed or not found in PATH."
            ) from exc

        # Collect input files.
        files: list[Path] = []
        for entry in self.input:
            p = Path(entry)
            if p.is_dir():
                for ext in VIDEO_EXTENSIONS:
                    files.extend(sorted(p.glob(f"*{ext}")))
            elif p.is_file():
                files.append(p)
            else:
                console.print(f"[yellow]Skipping (not found): {entry}[/yellow]")

        if not files:
            raise SystemExit("No video files found.")

        out_dir = Path(self.output_dir) if self.output_dir else None

        # Build work list, skipping files that already have output.
        work: list[tuple[Path, Path]] = []
        for path in files:
            dest_dir = out_dir or path.parent
            dest_dir.mkdir(parents=True, exist_ok=True)
            output_path = dest_dir / f"{path.stem}.mp4"

            if output_path.exists() and not self.overwrite:
                console.print(f"  [dim]skip[/dim]  {path.name}  (output exists)")
            else:
                work.append((path, output_path))

        if not work:
            console.print("\nNothing to transcode.")
            return

        n_jobs = min(self.jobs, len(work))
        console.print(
            f"Transcoding {len(work)} file(s)  (crf={self.crf}, jobs={n_jobs})\n"
        )

        t_start = time.monotonic()
        failed = 0

        src_to_dst = dict(work)

        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            futures = {
                pool.submit(transcode_video, src, dst, self.crf): src
                for src, dst in work
            }
            for future in as_completed(futures):
                src = futures[future]
                dst = src_to_dst[src]
                try:
                    future.result()
                    size_mb = dst.stat().st_size / (1024 * 1024)
                    console.print(
                        f"  [green]ok[/green]  {src.name}  →  {size_mb:.1f} MB"
                    )
                except subprocess.CalledProcessError as exc:
                    failed += 1
                    stderr = exc.stderr
                    if isinstance(stderr, bytes):
                        stderr = stderr.decode(errors="replace")
                    console.print(f"  [red]FAIL[/red]  {src.name}")
                    console.print(f"    {(stderr or '')[:500]}")

        elapsed = time.monotonic() - t_start
        console.print(
            f"\n[green]Done.[/green]  {len(work) - failed}/{len(work)} succeeded"
            f"  ({elapsed:.1f}s total)"
        )


def main() -> None:
    CliApp.run(TranscodeSettings)


if __name__ == "__main__":
    main()
