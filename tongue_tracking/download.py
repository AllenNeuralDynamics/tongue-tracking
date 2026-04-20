"""Session download utilities for AIND assets.

All settings can be stored in ``tt-download.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Example ``tt-download.toml``::

    sessions = [
        "behavior_745305_2024-12-12_10-58-57",
    ]
    paths = [
        "behavior-videos/SideCamera/",
        "behavior/Lickometer.harp",
    ]
    output_dir = "../data/vr_foraging"
    interactive = false
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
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
from rich.console import Console

logger = logging.getLogger(__name__)

# Module-level Console shared between logging (RichHandler) and the Live
# display.  Without a single shared Console, rich's Live area paints over
# the tail of any log record emitted while Live is active — symptom: an
# exception's final "ErrorType: message" line is silently clipped.
_console = Console(force_terminal=sys.stdout.isatty(), stderr=False)

API_GATEWAY_HOST = "api.allenneuraldynamics.org"
MAX_CONCURRENT_DOWNLOADS = 4


# ---------------------------------------------------------------------------
# Config schema (reusable as a structured sub-object)
# ---------------------------------------------------------------------------


class DownloadConfig(BaseModel):
    """Subset of download settings that describe *what* to fetch."""

    sessions: list[str] = Field(default_factory=list)
    paths: list[str] = Field(
        default_factory=list,
        description=(
            "Asset-relative files or directories to sync for every session. "
            "Examples: behavior-videos/SideCamera/ or behavior/Lickometer.harp"
        ),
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
    paths: list[str] = Field(
        default_factory=list,
        description=(
            "Asset-relative files or directories to sync for every session. "
            "Examples: behavior-videos/SideCamera/ or behavior/Lickometer.harp"
        ),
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
    dry_run: bool = Field(
        False,
        description=(
            "List files that would be downloaded (with size when available) "
            "without downloading them."
        ),
    )
    verbose: bool = Field(False, description="Enable verbose logging.")

    @property
    def download_config(self) -> DownloadConfig:
        """Return a :class:`DownloadConfig` built from the current settings."""
        return DownloadConfig(
            sessions=self.sessions,
            paths=self.paths,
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
        from rich.logging import RichHandler

        logging.basicConfig(
            level=logging.DEBUG if self.verbose else logging.INFO,
            format="%(name)s: %(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(console=_console, rich_tracebacks=True, show_path=False)],
        )
        if not self.sessions:
            raise SystemExit(
                "No sessions specified. Add them to tt-download.toml "
                "([sessions = [...]]) or pass --sessions on the CLI."
            )
        if not self.paths:
            raise SystemExit(
                "No paths specified. Add them to tt-download.toml "
                "([paths = [...]]) or pass --paths on the CLI."
            )

        download_sessions(
            config=self.download_config,
            output_dir=self.output_dir,
            max_workers=self.max_workers,
            interactive=self.interactive,
            dry_run=self.dry_run,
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


def _run_s3_sync_filtered(src: str, dest: Path, include_patterns: list[str]) -> None:
    """Run ``aws s3 sync`` while including only explicit filename patterns."""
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
    for pattern in include_patterns:
        cmd += ["--include", pattern]
    logger.info("Syncing filtered %s -> %s (patterns=%s)", src, dest, include_patterns)
    result = subprocess.run(
        cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    if result.stderr:
        logger.warning("AWS S3 sync stderr: %s", result.stderr)


def _s3_path_type(s3_uri: str) -> Literal["directory", "file", "missing"]:
    """Return whether an S3 URI is a directory-like prefix, file, or missing."""
    dir_result = subprocess.run(
        ["aws", "s3", "ls", s3_uri if s3_uri.endswith("/") else s3_uri + "/"],
        check=False,
        capture_output=True,
        text=True,
    )
    if dir_result.returncode == 0 and dir_result.stdout.strip():
        return "directory"

    file_result = subprocess.run(
        ["aws", "s3", "ls", s3_uri],
        check=False,
        capture_output=True,
        text=True,
    )
    if file_result.returncode == 0 and file_result.stdout.strip():
        return "file"

    return "missing"


def _parse_s3_ls_line(line: str) -> tuple[int, str] | None:
    """Parse one ``aws s3 ls`` output line into ``(size_bytes, key)``."""
    parts = line.strip().split(maxsplit=3)
    if len(parts) < 4:
        return None
    try:
        size = int(parts[2])
    except ValueError:
        return None
    return size, parts[3]


def _s3_file_size_bytes(s3_uri: str) -> int | None:
    """Return size in bytes for one S3 file URI, if available."""
    result = subprocess.run(
        ["aws", "s3", "ls", s3_uri],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        parsed = _parse_s3_ls_line(line)
        if parsed is not None:
            return parsed[0]
    return None


def _s3_list_files_recursive(s3_uri: str) -> list[tuple[str, int]]:
    """Return ``(s3_uri, size_bytes)`` entries under an S3 directory URI."""
    src = s3_uri if s3_uri.endswith("/") else s3_uri + "/"
    result = subprocess.run(
        ["aws", "s3", "ls", src, "--recursive"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return []

    bucket = urlparse(src).netloc
    files: list[tuple[str, int]] = []
    for line in result.stdout.splitlines():
        parsed = _parse_s3_ls_line(line)
        if parsed is None:
            continue
        size, key = parsed
        files.append((f"s3://{bucket}/{key}", size))
    return files


def _format_size(size_bytes: int) -> str:
    """Format byte size with binary units for logging."""
    units = ("B", "KB", "MB", "GB", "TB")
    value = float(size_bytes)
    for unit in units:
        if unit == "B" and value < 1024:
            return f"{int(value)} {unit}"
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{size_bytes} B"


def _download_s3_asset(
    s3_uri: str,
    output_root: Path,
    paths: list[str],
    dry_run: bool,
) -> tuple[int, int]:
    """Download explicit user-provided files/directories from one S3 asset."""
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3":
        logger.warning("Skipping non-s3 URI: %s", s3_uri)
        return 0, 0

    prefix_name = Path(parsed.path).name or parsed.netloc
    dest_dir = output_root / prefix_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    files_count = 0
    total_bytes = 0
    base_s3 = s3_uri.rstrip("/")
    for raw_path in paths:
        rel_path = raw_path.strip().strip("/")
        if not rel_path:
            logger.warning("Skipping empty path entry for asset %s", s3_uri)
            continue

        src = f"{base_s3}/{rel_path}"
        dest = dest_dir / rel_path
        path_type = _s3_path_type(src)

        if path_type == "directory":
            if dry_run:
                src_prefix = src if src.endswith("/") else src + "/"
                prefix_key = urlparse(src_prefix).path.lstrip("/")
                files = _s3_list_files_recursive(src_prefix)
                if not files:
                    logger.info("[dry-run] %s -> %s (no files)", src_prefix, dest)
                for file_uri, file_size in files:
                    key = urlparse(file_uri).path.lstrip("/")
                    rel_file = (
                        key[len(prefix_key) :] if key.startswith(prefix_key) else key
                    )
                    dest_file = dest / rel_file
                    logger.info(
                        "[dry-run] %s -> %s (%s)",
                        file_uri,
                        dest_file,
                        _format_size(file_size),
                    )
                    files_count += 1
                    total_bytes += file_size
            else:
                _run_s3_sync(src + "/", dest)
        elif path_type == "file":
            if dry_run:
                single_file_size = _s3_file_size_bytes(src)
                size_label = (
                    _format_size(single_file_size)
                    if single_file_size is not None
                    else "size unavailable"
                )
                logger.info("[dry-run] %s -> %s (%s)", src, dest, size_label)
                files_count += 1
                if single_file_size is not None:
                    total_bytes += single_file_size
            else:
                src_parent, _, filename = src.rpartition("/")
                if not src_parent or not filename:
                    logger.warning("Unable to derive file parent for %s", src)
                    continue
                _run_s3_sync_filtered(src_parent + "/", dest.parent, [filename])
        else:
            logger.info("Path not found for %s: %s", s3_uri, rel_path)

    return files_count, total_bytes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def download_sessions(
    config: DownloadConfig,
    output_dir: str | Path = "assets",
    max_workers: int = MAX_CONCURRENT_DOWNLOADS,
    interactive: bool = True,
    dry_run: bool = False,
) -> None:
    """Query DocDB for the sessions in *config* and download their S3 assets."""
    from aind_data_access_api.document_db import MetadataDbClient
    from rich.console import Group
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
        "Selected records: %s",
        json.dumps(records, indent=4, sort_keys=True, default=str),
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

    console = _console
    if interactive:
        action = "dry-run scan" if dry_run else "download"
        if not Confirm.ask(
            f"About to {action} {len(uris)} sessions. Proceed?", default=False
        ):
            logger.info("%s cancelled by user.", action.capitalize())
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
            "Scanning": "cyan",
            "Done": "green",
            "Scanned": "green",
            "Error": "red",
        }
        for uri in uris:
            status = statuses.get(uri, "Not started")
            style = style_map.get(status, "white")
            table.add_row(uri, f"[{style}]{status}[/{style}]")
        return table

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        scanned_files = 0
        scanned_bytes = 0
        futures: dict[Any, str] = {}
        for uri in uris:
            statuses[uri] = "Scanning" if dry_run else "Downloading"
            future = executor.submit(
                _download_s3_asset,
                uri,
                output_root,
                config.paths,
                dry_run,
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
                    file_count, byte_count = future.result()
                    if dry_run:
                        scanned_files += file_count
                        scanned_bytes += byte_count
                    statuses[uri] = "Scanned" if dry_run else "Done"
                except subprocess.CalledProcessError as exc:
                    statuses[uri] = "Error"
                    logger.error("Failed to download %s: %s", uri, exc)
                except Exception as exc:
                    statuses[uri] = "Error"
                    logger.exception("Unexpected error downloading %s: %s", uri, exc)

                progress.update(overall_task, advance=1)
                live.update(Group(progress, _render_status_table()))

    done_status = "Scanned" if dry_run else "Done"
    done = sum(1 for s in statuses.values() if s == done_status)
    failed = sum(1 for s in statuses.values() if s == "Error")
    if dry_run:
        logger.info(
            "Dry run complete: %d assets scanned, %d files listed (%s total), %d failed",
            done,
            scanned_files,
            _format_size(scanned_bytes),
            failed,
        )
    else:
        logger.info("Download complete: %d succeeded, %d failed", done, failed)


def main() -> None:
    CliApp.run(DownloadSettings)


if __name__ == "__main__":
    main()
