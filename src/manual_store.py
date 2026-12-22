"""Safe management of manual files exposed through the Streamlit data view."""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .ingest import SUPPORTED_SUFFIXES

MAX_MANUAL_BYTES = 1_000_000
_MAX_FILENAME_LENGTH = 120
_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]*$")


class ManualFileError(ValueError):
    """A manual file operation was rejected for a user-correctable reason."""


@dataclass(frozen=True)
class ManualFile:
    name: str
    size_bytes: int
    modified_at: float

    @property
    def modified_label(self) -> str:
        return datetime.fromtimestamp(self.modified_at).strftime("%Y-%m-%d %H:%M")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "modified_at": self.modified_at,
        }


def normalise_manual_filename(filename: str) -> str:
    """Return a safe top-level filename, stripping any directory components."""
    raw = str(filename or "").replace("\\", "/").strip()
    name = raw.rsplit("/", 1)[-1].strip()
    if not name:
        raise ManualFileError("Filename is empty.")
    if name.startswith("."):
        raise ManualFileError("Filenames cannot start with a dot.")
    if len(name) > _MAX_FILENAME_LENGTH:
        raise ManualFileError(f"Filename must be at most {_MAX_FILENAME_LENGTH} characters.")
    if not _FILENAME_RE.fullmatch(name):
        raise ManualFileError(
            "Use only letters, numbers, spaces, dots, underscores, and hyphens in filenames."
        )
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ManualFileError("Only .md, .markdown, and .txt files are supported.")
    return name


def _manual_path(manuals_dir: Path, filename: str) -> tuple[Path, str, Path]:
    directory = Path(manuals_dir).expanduser().resolve()
    name = normalise_manual_filename(filename)
    path = (directory / name).resolve()
    if path.parent != directory:
        raise ManualFileError("File must be stored directly inside the manuals directory.")
    return directory, name, path


def _to_manual_file(path: Path) -> ManualFile:
    stat = path.stat()
    return ManualFile(name=path.name, size_bytes=stat.st_size, modified_at=stat.st_mtime)


def list_manual_files(manuals_dir: Path) -> list[ManualFile]:
    """List supported manual files currently in ``manuals_dir``."""
    directory = Path(manuals_dir)
    if not directory.is_dir():
        return []
    files = [
        _to_manual_file(path)
        for path in directory.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return sorted(files, key=lambda item: item.name.casefold())


def read_manual_file(manuals_dir: Path, filename: str) -> str:
    """Read a manual as UTF-8 text."""
    _, name, path = _manual_path(manuals_dir, filename)
    if not path.is_file():
        raise ManualFileError(f"{name} does not exist.")
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ManualFileError(f"Could not read {name}: {exc}") from exc


def save_manual_file(
    manuals_dir: Path,
    filename: str,
    content: str | bytes,
    *,
    overwrite: bool = False,
) -> ManualFile:
    """Create or replace a manual, validating name, encoding, size, and content."""
    directory, name, path = _manual_path(manuals_dir, filename)

    if isinstance(content, (bytes, bytearray)):
        try:
            text = bytes(content).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ManualFileError("File must be UTF-8 text.") from exc
    elif isinstance(content, str):
        text = content
    else:
        raise ManualFileError("File content must be text or bytes.")

    if not text.strip():
        raise ManualFileError("File is empty.")
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_MANUAL_BYTES:
        raise ManualFileError(
            f"File is too large ({len(encoded):,} bytes); the limit is "
            f"{MAX_MANUAL_BYTES:,} bytes."
        )
    if path.exists():
        if not path.is_file():
            raise ManualFileError(f"{name} exists and is not a regular file.")
        if not overwrite:
            raise ManualFileError(
                f"{name} already exists. Enable replace or remove it first."
            )

    try:
        directory.mkdir(parents=True, exist_ok=True)
        temp_path = directory / f".{name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            temp_path.write_bytes(encoded)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    except OSError as exc:
        raise ManualFileError(f"Could not write {name}: {exc}") from exc
    return _to_manual_file(path)


def delete_manual_file(
    manuals_dir: Path, filename: str, *, keep_last: bool = True
) -> str:
    """Remove a manual file. By default at least one manual must remain."""
    directory, name, path = _manual_path(manuals_dir, filename)
    if not path.is_file():
        raise ManualFileError(f"{name} does not exist.")
    if keep_last:
        remaining = [item for item in list_manual_files(directory) if item.name != name]
        if not remaining:
            raise ManualFileError("At least one manual file must remain in the data folder.")
    try:
        path.unlink()
    except OSError as exc:
        raise ManualFileError(f"Could not remove {name}: {exc}") from exc
    return name
