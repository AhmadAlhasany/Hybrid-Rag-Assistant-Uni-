"""Markdown ingestion and heading-aware chunking for the local manuals."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import Settings

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class IngestError(RuntimeError):
    """Raised when a manual corpus cannot be read or contains no chunks."""


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage with enough metadata to render a citation."""

    chunk_id: str
    source: str
    title: str
    section: str
    text: str
    chunk_index: int

    @property
    def embedding_text(self) -> str:
        """Text indexed by BM25 and the dense encoder (includes headings)."""
        return f"{self.title}\n{self.section}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            source=str(data["source"]),
            title=str(data["title"]),
            section=str(data["section"]),
            text=str(data["text"]),
            chunk_index=int(data["chunk_index"]),
        )


def manual_files(manuals_dir: Path) -> list[Path]:
    """Return supported manual files in deterministic order."""
    directory = Path(manuals_dir)
    if not directory.is_dir():
        raise IngestError(f"Manuals directory does not exist: {directory}")
    files = sorted(
        (
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ),
        key=lambda path: str(path.relative_to(directory)).casefold(),
    )
    if not files:
        raise IngestError(
            f"No manuals found in {directory}. Add .md, .markdown, or .txt files."
        )
    return files


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    return slug[:60] or "section"


def _clean_heading(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().strip("#").strip()


def _stem_title(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip().title() or path.name


def parse_markdown_sections(text: str, fallback_title: str) -> tuple[str, list[tuple[str, str]]]:
    """Split Markdown into ``(title, [(section_path, body), ...])``.

    H1 is treated as the document title. H2–H6 headings build a breadcrumb
    path (for example ``Fault code reference > F01 — Output overcurrent``) so
    that a citation always tells the reader where a passage came from.
    Headings inside fenced code blocks are ignored.
    """
    title = fallback_title
    heading_stack: list[tuple[int, str]] = []
    body: list[str] = []
    sections: list[tuple[str, str]] = []
    in_fence = False

    def current_section() -> str:
        path = " > ".join(heading for _, heading in heading_stack)
        return path or "Overview"

    def flush() -> None:
        if not body:
            return
        content = "\n".join(body).strip()
        body.clear()
        if content:
            sections.append((current_section(), content))

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            body.append(line)
            continue

        match = None if in_fence else _HEADING_RE.match(line)
        if not match:
            body.append(line)
            continue

        level = len(match.group(1))
        heading = _clean_heading(match.group(2))
        if not heading:
            body.append(line)
            continue

        flush()
        if level == 1:
            title = heading
            heading_stack.clear()
            continue

        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, heading))

    flush()

    # Leading text before the first H2 is kept as an "Overview" section.
    # Merge a pure-rule/preamble-only leading chunk only if it has real text.
    if not sections:
        raw = text.strip()
        if raw:
            sections.append(("Overview", raw))
    return title, sections


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a long section into overlapping, word-safe windows.

    Cuts prefer paragraph breaks, then line breaks, then spaces, always in the
    second half of the window so chunks stay close to ``chunk_size``.
    """
    text = text.strip()
    if not text:
        return []
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")
    if len(text) <= chunk_size:
        return [text]

    pieces: list[str] = []
    length = len(text)
    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            search_from = start + chunk_size // 2
            cut = text.rfind("\n\n", search_from, end)
            if cut == -1:
                cut = text.rfind("\n", search_from, end)
            if cut == -1:
                cut = text.rfind(" ", search_from, end)
            if cut != -1:
                end = cut

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Do not begin a chunk in the middle of a word.
        if (
            next_start < length
            and text[next_start - 1] not in " \n\t"
            and text[next_start] not in " \n\t"
        ):
            next_space = text.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1
        if next_start <= start:
            next_start = end
        start = next_start

    return pieces


def _section_chunks(
    relative_source: str,
    title: str,
    sections: list[tuple[str, str]],
    chunk_size: int,
    chunk_overlap: int,
    start_index: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = start_index
    for section_ordinal, (section, body) in enumerate(sections, start=1):
        for part_index, piece in enumerate(
            split_text(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap), start=1
        ):
            digest = hashlib.sha1(
                f"{relative_source}|{section}|{part_index}|{piece[:80]}".encode("utf-8")
            ).hexdigest()[:8]
            chunks.append(
                Chunk(
                    chunk_id=(
                        f"{relative_source}::s{section_ordinal:02d}"
                        f"-{_slugify(section)[:36]}::p{part_index}-{digest}"
                    ),
                    source=relative_source,
                    title=title,
                    section=section,
                    text=piece,
                    chunk_index=ordinal,
                )
            )
            ordinal += 1
    return chunks


def load_chunks(
    manuals_dir: Path,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 160,
) -> list[Chunk]:
    """Load every supported manual under ``manuals_dir`` and chunk it."""
    directory = Path(manuals_dir)
    files = manual_files(directory)
    all_chunks: list[Chunk] = []
    for path in files:
        relative = str(path.relative_to(directory)).replace("\\", "/")
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise IngestError(f"Could not read manual {path}: {exc}") from exc
        fallback_title = _stem_title(path)
        if path.suffix.lower() == ".txt":
            title, sections = fallback_title, [("Overview", raw.strip())]
        else:
            title, sections = parse_markdown_sections(raw, fallback_title)
        sections = [(section, body) for section, body in sections if body.strip()]
        if not sections:
            logger.warning("Skipping empty manual: %s", path)
            continue
        all_chunks.extend(
            _section_chunks(
                relative_source=relative,
                title=title,
                sections=sections,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                start_index=len(all_chunks),
            )
        )

    if not all_chunks:
        raise IngestError(f"No chunks were produced from manuals in {directory}.")
    return all_chunks


def ingest_from_settings(settings: Settings) -> list[Chunk]:
    """Convenience wrapper for CLI/app use."""
    chunks = load_chunks(
        settings.manuals_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    logger.info(
        "Loaded %d chunks from %d manuals in %s",
        len(chunks),
        len({chunk.source for chunk in chunks}),
        settings.manuals_dir,
    )
    return chunks
