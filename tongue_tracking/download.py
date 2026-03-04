"""Session download utilities for AIND behavior-video assets.

All settings can be stored in ``tt-download.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Example ``tt-download.toml``::

    sessions = [
        "behavior_745305_2024-12-12_10-58-57",
    ]
    cameras = ["side", "bottom"]   # omit to download all cameras
    camera_style = "subdirectory"  # or "flat" for dynamic-foraging layout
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
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field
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
    camera_style: Literal["subdirectory", "flat"] = Field(
        default="subdirectory",
        description=(
            "How cameras are organised inside behavior-videos/. "
            '"subdirectory" expects <CameraName>/video.mp4 (AIND file standards). '
            '"flat" expects <camera_name>.avi alongside <camera_name>.csv '
            "(dynamic foraging)."
        ),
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
    camera_style: Literal["subdirectory", "flat"] = Field(
        default="subdirectory",
        description=(
            "How cameras are organised inside behavior-videos/. "
            '"subdirectory" expects <CameraName>/video.mp4 (AIND file standards). '
            '"flat" expects <camera_name>.avi alongside <camera_name>.csv '
            "(dynamic foraging)."
        ),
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
            camera_style=self.camera_style,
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
            CliSettingsSource(settings_cls, cli_parse_args=True, cli_kebab_case=True),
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


def _s3_ls(prefix: str) -> list[str]:
    """Return immediate children (files and prefixes) under *prefix*.

    Uses ``aws s3 ls`` with a trailing ``/`` so that S3 returns only
    direct children (delimiter-based, no recursion).  Returns raw
    output lines, or an empty list when the prefix does not exist.
    """
    result = subprocess.run(
        ["aws", "s3", "ls", prefix if prefix.endswith("/") else prefix + "/"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return []
    return result.stdout.strip().splitlines()


def _find_behavior_videos_prefix(s3_uri: str) -> str:
    """Discover the S3 prefix that contains ``behavior-videos/``.

    Strategy (at most 2 cheap ``aws s3 ls`` calls):

    1. Check ``{s3_uri}/behavior-videos/`` directly (AIND file-standards layout).
    2. Otherwise list ``{s3_uri}/behavior/`` and look one level deeper for a
       sub-prefix that contains ``behavior-videos/`` (dynamic-foraging layout).

    Returns the full S3 URI to the ``behavior-videos/`` directory.
    Raises ``RuntimeError`` if it cannot be found.
    """
    base = s3_uri.rstrip("/")

    # 1. Standard layout: behavior-videos/ at asset root
    if _s3_ls(f"{base}/behavior-videos/"):
        logger.debug("Found behavior-videos/ at asset root")
        return f"{base}/behavior-videos"

    # 2. Nested layout: behavior/<sub>/behavior-videos/
    lines = _s3_ls(f"{base}/behavior/")
    for line in lines:
        # aws s3 ls lines for prefixes look like: "                           PRE <name>/"
        if "PRE " in line:
            sub = line.strip().removeprefix("PRE ").rstrip("/")
            nested = f"{base}/behavior/{sub}/behavior-videos"
            if _s3_ls(nested):
                logger.debug("Found behavior-videos/ at behavior/%s/", sub)
                return nested

    raise RuntimeError(
        f"Could not find behavior-videos/ in {s3_uri}. "
        "Checked asset root and one level under behavior/."
    )


def _run_s3_sync_flat(src: str, dest: Path, cameras: list[str]) -> None:
    """Sync specific cameras from a flat ``behavior-videos/`` directory.

    Uses ``--exclude`` / ``--include`` so only files matching
    ``<camera_name>.*`` are downloaded.
    """
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        "aws",
        "s3",
        "sync",
        src if src.endswith("/") else src + "/",
        str(dest),
        "--no-progress",
        "--only-show-errors",
        "--exclude",
        "*",
    ]
    for camera in cameras:
        cmd += ["--include", f"{camera}.*"]
    logger.info("Flat sync (%s): %s -> %s", ", ".join(cameras), src, dest)
    result = subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    if result.stderr:
        logger.warning("AWS S3 sync stderr: %s", result.stderr)


def _download_s3_asset(
    s3_uri: str,
    output_root: Path,
    cameras: list[str] | None,
    camera_style: Literal["subdirectory", "flat"],
    lickometer_path: list[str] | None,
) -> None:
    """Download cameras (and optionally lickometer) from one S3 asset.

    The ``behavior-videos/`` directory is auto-discovered (it may be at
    the asset root or nested under ``behavior/<session>/``).

    Steps:
    1. Camera sync — all of ``behavior-videos/`` when *cameras* is ``None``,
       or filtered by *camera_style* when a camera list is provided.
    2. Lickometer sync — explicit sub-paths, only when *lickometer_path* is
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
    bv_prefix = _find_behavior_videos_prefix(base_s3)
    bv_dest = dest_dir / "behavior-videos"

    # 1. Camera (behavior-videos) sync ─────────────────────────────────────────
    if not cameras:  # None or [] → download all
        _run_s3_sync(bv_prefix + "/", bv_dest)
    elif camera_style == "flat":
        _run_s3_sync_flat(bv_prefix, bv_dest, cameras)
    else:
        for camera in cameras:
            _run_s3_sync(
                f"{bv_prefix}/{camera}/",
                bv_dest / camera,
            )

    # 2. Lickometer sync ───────────────────────────────────────────────────────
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

    query = {"name": {"$in": config.sessions}}
    projection = {"name": 1, "location": 1, "subject.subject_id": 1}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(
                lambda v: MetadataDbClient(
                    host=API_GATEWAY_HOST, version=v
                ).retrieve_docdb_records(filter_query=query, projection=projection),
                version,
            ): version
            for version in ("v1", "v2")
        }

        records_by_version: dict[str, list[dict[str, Any]]] = {"v1": [], "v2": []}
        for future in as_completed(futures):
            version = futures[future]
            try:
                records_by_version[version].extend(future.result())
            except Exception:
                logger.warning("DocDB %s query failed", version, exc_info=True)

    def _record_key(record: dict[str, Any]) -> str:
        """Stable key for cross-version de-duplication."""
        name = record.get("name")
        if isinstance(name, str) and name:
            return f"name:{name}"

        locs = sorted(_extract_s3_locations(record))
        if locs:
            return "loc:" + "|".join(locs)

        rid = record.get("_id")
        return f"id:{rid!s}"

    v2_records = records_by_version["v2"]
    v1_records = records_by_version["v1"]

    v2_keys = {_record_key(rec) for rec in v2_records}
    filtered_v1 = [rec for rec in v1_records if _record_key(rec) not in v2_keys]
    overlap_count = len(v1_records) - len(filtered_v1)

    # v2 first, then v1-only records
    records = [*v2_records, *filtered_v1]

    logger.info(
        "Retrieved records: v1=%d, v2=%d, overlaps=%d, selected=%d (v2 preferred)",
        len(v1_records),
        len(v2_records),
        overlap_count,
        len(records),
    )
    logger.debug(
        "Selected records: %s", json.dumps(records, indent=4, sort_keys=True, default=str)
    )

    uris: list[str] = []
    seen_uris: set[str] = set()
    for record in records:
        for uri in _extract_s3_locations(record):
            if uri not in seen_uris:
                seen_uris.add(uri)
                uris.append(uri)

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
                config.camera_style,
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
