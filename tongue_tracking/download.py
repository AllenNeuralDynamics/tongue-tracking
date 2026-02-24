"""Session list and download utilities for VR foraging data.

All settings can be stored in ``tt-download.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Example ``tt-download.toml``::

    sessions = [
        "behavior_745305_2024-12-12_10-58-57",
    ]
    cameras = ["side", "bottom"]   # omit to download all cameras
    lickometer_path = []           # empty list to skip lickometer
    output_dir = "../data/vr_foraging"
    interactive = false
"""

from __future__ import annotations

import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

logger = logging.getLogger(__name__)

API_GATEWAY_HOST = "api.allenneuraldynamics.org"
MAX_CONCURRENT_DOWNLOADS = 4

# Excluded from the base sync when lickometer_path is falsy (None or []).
_DEFAULT_LICKOMETER_EXCLUDES: list[str] = ["behavior/Lickometer.harp"]


# ---------------------------------------------------------------------------
# Config schema (reusable as a structured sub-object)
# ---------------------------------------------------------------------------


class DownloadConfig(BaseModel):
    """Subset of download settings that describe *what* to fetch."""

    sessions: list[str] = Field(default_factory=list)
    cameras: list[str] | None = Field(
        default=None,
        description="Camera names under behavior-videos/. Null downloads all cameras.",
    )
    lickometer_path: list[str] | None = Field(
        default=["behavior/Lickometer.harp"],
        description="Sub-paths to sync for lickometer data. Null or [] skips lickometer.",
    )


# ---------------------------------------------------------------------------
# Settings  (CLI > tt-download.toml > defaults, no env vars)
# ---------------------------------------------------------------------------


class DownloadSettings(BaseSettings):
    """Complete settings for tt-download.

    All :class:`DownloadConfig` fields can be set in ``tt-download.toml``
    or on the command line.  Use :attr:`download_config` to obtain the
    validated config object.
    """

    model_config = SettingsConfigDict(toml_file="tt-download.toml")

    # ── DownloadConfig fields ──────────────────────────────────────────────────
    sessions: list[str] = Field(default_factory=list)
    cameras: list[str] | None = Field(
        default=None,
        description="Camera names under behavior-videos/. Null downloads all cameras.",
    )
    lickometer_path: list[str] | None = Field(
        default=["behavior/Lickometer.harp"],
        description="Sub-paths to sync for lickometer data. Null or [] skips lickometer.",
    )

    # ── Behaviour fields ───────────────────────────────────────────────────────
    output_dir: Path = Field(
        Path("../data/vr_foraging"),
        description="Local directory to sync assets into.",
    )
    max_workers: int = Field(
        MAX_CONCURRENT_DOWNLOADS,
        description="Maximum number of concurrent aws s3 sync processes.",
    )
    interactive: bool = Field(
        True, description="Prompt for confirmation before downloading."
    )
    verbose: bool = Field(False, description="Enable verbose logging.")

    @property
    def download_config(self) -> DownloadConfig:
        """Return a :class:`DownloadConfig` built from the current settings."""
        return DownloadConfig(
            sessions=self.sessions,
            cameras=self.cameras,
            lickometer_path=self.lickometer_path,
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
        logging.basicConfig(level=logging.DEBUG if self.verbose else logging.INFO)
        if not self.sessions:
            raise SystemExit(
                "No sessions specified. Add them to tt-download.toml "
                "([sessions = [...]]) or pass --sessions on the CLI."
            )

        download_sessions(
            config=self.download_config,
            output_dir=self.output_dir,
            max_workers=self.max_workers,
            interactive=self.interactive,
        )


# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------


def _check_aws_cli() -> None:
    """Raise ``RuntimeError`` if the AWS CLI is not available."""
    try:
        subprocess.run(
            ["aws", "--version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            "AWS CLI is not installed or not found in PATH. "
            "Please install it to proceed."
        ) from exc


def _extract_s3_locations(record: dict[str, Any]) -> list[str]:
    """Best-effort extraction of S3 URIs from a record's ``location`` field."""

    locations: list[str] = []
    raw_location = record.get("location")

    def _handle_one(item: Any) -> None:
        if isinstance(item, str) and item.startswith("s3://"):
            locations.append(item)
            return
        if isinstance(item, dict):
            uri = None
            if "s3_uri" in item and isinstance(item["s3_uri"], str):
                uri = item["s3_uri"]
            elif "bucket" in item and "key" in item:
                bucket, key = item["bucket"], item["key"]
                if isinstance(bucket, str) and isinstance(key, str):
                    uri = f"s3://{bucket}/{key}"
            if uri and isinstance(uri, str) and uri.startswith("s3://"):
                locations.append(uri)

    if isinstance(raw_location, list):
        for sub in raw_location:
            if isinstance(sub, list):
                for subsub in sub:
                    _handle_one(subsub)
            else:
                _handle_one(sub)
    else:
        _handle_one(raw_location)

    return locations


def _run_s3_sync(src: str, dest: Path) -> None:
    """Run ``aws s3 sync src dest`` with standard quiet flags."""
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["aws", "s3", "sync", src, str(dest), "--no-progress", "--only-show-errors"]
    logger.info("Syncing %s -> %s", src, dest)
    # Keep stderr visible to see any errors or warnings
    result = subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    if result.stderr:
        logger.warning("AWS S3 sync stderr: %s", result.stderr)


def _download_s3_asset(
    s3_uri: str,
    output_root: Path,
    cameras: list[str] | None,
    lickometer_path: list[str] | None,
) -> None:
    """Download one S3 asset with configurable camera and lickometer filtering.

    Steps:
    1. Base sync — everything except ``behavior-videos/`` and lickometer paths.
    2. Camera sync — all of ``behavior-videos/`` when *cameras* is ``None``,
       or only the named sub-folders when a list is provided.
    3. Lickometer sync — explicit sub-paths, only when *lickometer_path* is
       non-empty (truthy). Use ``None`` or ``[]`` to skip.
    """
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3":
        logger.warning("Skipping non-s3 URI: %s", s3_uri)
        return

    prefix_name = Path(parsed.path).name or parsed.netloc
    dest_dir = output_root / prefix_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    base_s3 = s3_uri.rstrip("/")

    # Always exclude lickometer paths from the base sync so they are handled
    # exclusively by the explicit lickometer step (or skipped entirely).
    # When lickometer_path is specified, exclude the entire behavior/ folder
    # to prevent downloading unwanted behavior data.
    # When lickometer_path is falsy we still exclude the hardcoded defaults.
    lickometer_excludes = (
        lickometer_path if lickometer_path else _DEFAULT_LICKOMETER_EXCLUDES
    )

    # 1. Base sync ─────────────────────────────────────────────────────────────
    cmd = [
        "aws",
        "s3",
        "sync",
        s3_uri,
        str(dest_dir),
        "--exclude",
        "behavior-videos/*",
        "--no-progress",
        "--only-show-errors",
    ]

    # If lickometer paths are specified, exclude the entire behavior/ folder
    # to prevent downloading other behavior data. The lickometer sync will
    # handle downloading only the requested paths.
    if lickometer_path:
        cmd += ["--exclude", "behavior/*"]
    else:
        # When lickometer is skipped, still exclude the default lickometer paths
        for lp in lickometer_excludes:
            cmd += ["--exclude", f"{lp}/*"]

    logger.info("Base sync: %s -> %s", s3_uri, dest_dir)
    subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    # 2. Camera (behavior-videos) sync ─────────────────────────────────────────
    if cameras is None:
        _run_s3_sync(f"{base_s3}/behavior-videos/", dest_dir / "behavior-videos")
    else:
        for camera in cameras:
            _run_s3_sync(
                f"{base_s3}/behavior-videos/{camera}/",
                dest_dir / "behavior-videos" / camera,
            )

    # 3. Lickometer sync ───────────────────────────────────────────────────────
    if lickometer_path:  # falsy (None or []) → skip
        for lp in lickometer_path:
            lick_src = f"{base_s3}/{lp}/"
            lick_dest = dest_dir / Path(lp)
            logger.info("Lickometer sync: %s -> %s", lick_src, lick_dest)
            _run_s3_sync(lick_src, lick_dest)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def download_sessions(
    config: DownloadConfig,
    output_dir: str | Path = "assets",
    max_workers: int = MAX_CONCURRENT_DOWNLOADS,
    interactive: bool = True,
) -> None:
    """Query DocDB for the sessions in *config* and download their S3 assets."""
    from aind_data_access_api.document_db import MetadataDbClient
    from rich.console import Console, Group
    from rich.live import Live
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn
    from rich.prompt import Confirm
    from rich.table import Table

    _check_aws_cli()

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    client = MetadataDbClient(host=API_GATEWAY_HOST, version="v2")
    records = client.retrieve_docdb_records(
        filter_query={"name": {"$in": config.sessions}},
        projection={"name": 1, "location": 1, "subject.subject_id": 1},
    )

    logger.info("Retrieved %d records from DocDB", len(records))
    logger.debug(
        "Records: %s", json.dumps(records, indent=4, sort_keys=True, default=str)
    )

    uris: list[str] = []
    for record in records:
        uris.extend(_extract_s3_locations(record))

    if not uris:
        logger.info("No S3 assets found to download.")
        return

    console = Console()
    if interactive:
        if not Confirm.ask(
            f"About to download {len(uris)} sessions. Proceed?", default=False
        ):
            logger.info("Download cancelled by user.")
            return

    statuses: dict[str, str] = {uri: "Not started" for uri in uris}

    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
    )
    overall_task = progress.add_task("Overall", total=len(uris))

    def _render_status_table() -> Table:
        table = Table(show_header=True, header_style="bold")
        table.add_column("Asset")
        table.add_column("Status")
        style_map = {
            "Not started": "dim",
            "Downloading": "cyan",
            "Done": "green",
            "Error": "red",
        }
        for uri in uris:
            status = statuses.get(uri, "Not started")
            style = style_map.get(status, "white")
            table.add_row(uri, f"[{style}]{status}[/{style}]")
        return table

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: dict[Any, str] = {}
        for uri in uris:
            statuses[uri] = "Downloading"
            future = executor.submit(
                _download_s3_asset,
                uri,
                output_root,
                config.cameras,
                config.lickometer_path,
            )
            futures[future] = uri

        with Live(
            Group(progress, _render_status_table()),
            console=console,
            refresh_per_second=4,
        ) as live:
            for future in as_completed(futures):
                uri = futures[future]
                try:
                    future.result()
                    statuses[uri] = "Done"
                except subprocess.CalledProcessError as exc:
                    statuses[uri] = "Error"
                    logger.error("Failed to download %s: %s", uri, exc)
                except Exception as exc:
                    statuses[uri] = "Error"
                    logger.exception("Unexpected error downloading %s: %s", uri, exc)

                progress.update(overall_task, advance=1)
                live.update(Group(progress, _render_status_table()))

    done = sum(1 for s in statuses.values() if s == "Done")
    failed = sum(1 for s in statuses.values() if s == "Error")
    logger.info("Download complete: %d succeeded, %d failed", done, failed)


def main() -> None:
    CliApp.run(DownloadSettings)


if __name__ == "__main__":
    main()
