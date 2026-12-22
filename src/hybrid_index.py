"""Hybrid BM25 + FAISS dense retrieval with reciprocal-rank fusion."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk, IngestError, load_chunks, manual_files
from .text_utils import search_tokens

logger = logging.getLogger(__name__)

INDEX_FORMAT_VERSION = 1
INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


class LocalIndexError(RuntimeError):
    """Base error for local index operations."""


class IndexCompatibilityError(LocalIndexError):
    """The saved index belongs to different manuals, settings, or an embedder."""


class IndexBuildError(LocalIndexError):
    """The dense index could not be built from the embedder output."""


class Embedder(Protocol):
    """Minimal interface shared by the real embedder and test doubles."""

    model_name: str

    def encode(
        self, texts: Sequence[str], normalize_embeddings: bool = True
    ) -> np.ndarray:
        ...


class SentenceTransformerEmbedder:
    """Lazy, CPU-only wrapper around ``sentence-transformers``."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        batch_size: int = 32,
        max_threads: int = 4,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_threads = max(1, max_threads)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise IndexBuildError(
                "sentence-transformers is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        # Keep CPU usage predictable on shared machines and servers.
        try:
            torch.set_num_threads(min(self.max_threads, max(1, os.cpu_count() or 1)))
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # set_num_interop_threads can only be called before parallel work starts.
            pass

        try:
            self._model = SentenceTransformer(self.model_name, device="cpu")
        except Exception as exc:  # pragma: no cover - network/cache dependent
            raise LocalIndexError(
                f"Could not load embedding model {self.model_name!r}: {exc}. "
                "The first run downloads all-MiniLM-L6-v2 (~90 MB) from Hugging Face; "
                "check network access or warm the Hugging Face cache."
            ) from exc
        return self._model

    def encode(
        self, texts: Sequence[str], normalize_embeddings: bool = True
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._load()
        try:
            vectors = model.encode(
                list(texts),
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=normalize_embeddings,
            )
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise IndexBuildError(
                f"Embedding with {self.model_name!r} failed: {exc}"
            ) from exc
        return np.ascontiguousarray(vectors, dtype=np.float32)


@dataclass(frozen=True)
class RetrievedChunk:
    """A ranked chunk plus the component ranks/scores that produced it."""

    chunk: Chunk
    rank: int
    fused_score: float
    lexical_rank: int | None
    dense_rank: int | None
    lexical_score: float
    dense_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "fused_score": round(self.fused_score, 6),
            "lexical_rank": self.lexical_rank,
            "dense_rank": self.dense_rank,
            "lexical_score": round(self.lexical_score, 4),
            "dense_score": round(self.dense_score, 4),
            **self.chunk.to_dict(),
        }


def _build_bm25(chunks: Sequence[Chunk]) -> BM25Okapi:
    corpus = [search_tokens(chunk.embedding_text) for chunk in chunks]
    return BM25Okapi(corpus)


def corpus_fingerprint(
    manuals_dir: Path, *, chunk_size: int, chunk_overlap: int
) -> str:
    """Fingerprint source manuals and chunking settings to invalidate stale indexes."""
    digest = hashlib.sha256()
    directory = Path(manuals_dir)
    for path in manual_files(directory):
        relative = str(path.relative_to(directory)).replace("\\", "/")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError as exc:
            raise IngestError(f"Could not read manual {path}: {exc}") from exc
        digest.update(b"\0")
    digest.update(f"chunk_size={chunk_size};chunk_overlap={chunk_overlap}".encode())
    return digest.hexdigest()


def _as_float32_matrix(vectors: Any) -> np.ndarray:
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise IndexBuildError(
            f"Embedder must return a 2-D matrix, got shape {getattr(matrix, 'shape', None)}."
        )
    return matrix


class HybridIndex:
    """In-memory retrieval state backed by FAISS and persisted to disk."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        bm25: BM25Okapi,
        faiss_index: faiss.Index,
        embedder: Embedder,
        index_dir: Path | None = None,
        rrf_k: int = 60,
        fingerprint: str = "",
    ) -> None:
        if not chunks:
            raise IndexBuildError("Cannot create an index without chunks.")
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
        self.chunks: tuple[Chunk, ...] = tuple(chunks)
        self._bm25 = bm25
        self._index = faiss_index
        self.embedder = embedder
        self.index_dir = Path(index_dir) if index_dir is not None else None
        self.rrf_k = rrf_k
        self.fingerprint = fingerprint

    # ------------------------------------------------------------------ stats
    @property
    def dimension(self) -> int:
        return int(self._index.d)

    @property
    def document_count(self) -> int:
        return len({chunk.source for chunk in self.chunks})

    @property
    def index_dir_info(self) -> str | None:
        return str(self.index_dir) if self.index_dir is not None else None

    def stats(self) -> dict[str, Any]:
        return {
            "chunk_count": len(self.chunks),
            "document_count": self.document_count,
            "dimension": self.dimension,
            "embedding_model": self.embedder.model_name,
            "rrf_k": self.rrf_k,
            "fingerprint": self.fingerprint,
            "index_dir": self.index_dir_info,
        }

    # ------------------------------------------------------------------ query
    def search(self, query: str, top_k: int | None = None, *, k: int = 12) -> list[RetrievedChunk]:
        """Retrieve chunks using BM25 + dense embeddings fused with RRF."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k is None:
            top_k = 5
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        limit = min(int(k), len(self.chunks))
        if limit < 1:
            return []

        # 1. Lexical ranking. BM25Okapi can emit negative IDF scores for terms
        # present in most documents, so any positive score is a real match.
        query_terms = search_tokens(query)
        lexical_scores = np.asarray(self._bm25.get_scores(query_terms), dtype=np.float64)
        lexical_candidates = [
            (int(index), float(lexical_scores[index]))
            for index in np.argsort(-lexical_scores, kind="stable")[:limit]
            if float(lexical_scores[index]) > 0.0
        ]

        # 2. Dense ranking through normalized inner product (cosine similarity).
        query_vector = _as_float32_matrix(
            self.embedder.encode([query], normalize_embeddings=True)
        )
        if query_vector.shape[1] != self.dimension:
            raise IndexBuildError(
                f"Query embedding dimension {query_vector.shape[1]} does not match "
                f"index dimension {self.dimension}."
            )
        dense_scores, dense_indices = self._index.search(query_vector, limit)
        dense_candidates = [
            (int(idx), float(score))
            for idx, score in zip(dense_indices[0], dense_scores[0])
            if idx >= 0
        ]
        dense_candidates.sort(key=lambda item: (-item[1], item[0]))

        # 3. Reciprocal rank fusion: sum 1 / (rrf_k + rank) per candidate.
        fused_scores: dict[int, float] = defaultdict(float)
        lexical_rank: dict[int, int] = {}
        lexical_score: dict[int, float] = {}
        dense_rank: dict[int, int] = {}
        dense_score: dict[int, float] = {}

        for rank, (index, score) in enumerate(lexical_candidates, start=1):
            fused_scores[index] += 1.0 / (self.rrf_k + rank)
            lexical_rank[index] = rank
            lexical_score[index] = score

        for rank, (index, score) in enumerate(dense_candidates, start=1):
            fused_scores[index] += 1.0 / (self.rrf_k + rank)
            dense_rank[index] = rank
            dense_score[index] = score

        ordered = sorted(
            fused_scores.items(),
            key=lambda item: (
                -item[1],
                -dense_score.get(item[0], float("-inf")),
                self.chunks[item[0]].chunk_index,
            ),
        )[:top_k]

        return [
            RetrievedChunk(
                chunk=self.chunks[index],
                rank=rank,
                fused_score=score,
                lexical_rank=lexical_rank.get(index),
                dense_rank=dense_rank.get(index),
                lexical_score=lexical_score.get(index, 0.0),
                dense_score=dense_score.get(index, 0.0),
            )
            for rank, (index, score) in enumerate(ordered, start=1)
        ]

    # ------------------------------------------------------------------ build / persistence
    @classmethod
    def build(
        cls,
        manuals_dir: Path,
        index_dir: Path,
        embedder: Embedder,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 160,
        rrf_k: int = 60,
        persist: bool = True,
    ) -> "HybridIndex":
        chunks = load_chunks(
            manuals_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        logger.info("Building hybrid index over %d chunks from %s", len(chunks), manuals_dir)
        matrix = _as_float32_matrix(
            embedder.encode(
                [chunk.embedding_text for chunk in chunks],
                normalize_embeddings=True,
            )
        )
        if matrix.shape[0] != len(chunks):
            raise IndexBuildError(
                f"Embedder returned {matrix.shape[0]} vectors for {len(chunks)} chunks."
            )
        faiss_index = faiss.IndexFlatIP(matrix.shape[1])
        faiss_index.add(matrix)

        fingerprint = corpus_fingerprint(
            manuals_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        index = cls(
            chunks,
            bm25=_build_bm25(chunks),
            faiss_index=faiss_index,
            embedder=embedder,
            index_dir=index_dir,
            rrf_k=rrf_k,
            fingerprint=fingerprint,
        )
        if persist:
            index.persist(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return index

    def persist(self, *, chunk_size: int, chunk_overlap: int) -> None:
        """Write the FAISS index and metadata atomically into ``index_dir``."""
        if self.index_dir is None:
            raise LocalIndexError("No index_dir configured for persistence.")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = self.index_dir / INDEX_FILENAME
        metadata_path = self.index_dir / METADATA_FILENAME
        temp_faiss = self.index_dir / f".{INDEX_FILENAME}.tmp"
        temp_metadata = self.index_dir / f".{METADATA_FILENAME}.tmp"

        try:
            faiss.write_index(self._index, str(temp_faiss))
            os.replace(temp_faiss, faiss_path)

            metadata = {
                "format_version": INDEX_FORMAT_VERSION,
                "fingerprint": self.fingerprint,
                "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "embedding_model": self.embedder.model_name,
                "dimension": self.dimension,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "chunk_count": len(self.chunks),
                "chunks": [chunk.to_dict() for chunk in self.chunks],
            }
            temp_metadata.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(temp_metadata, metadata_path)
        except Exception as exc:
            for temp_path in (temp_faiss, temp_metadata):
                temp_path.unlink(missing_ok=True)
            raise LocalIndexError(f"Could not persist index to {self.index_dir}: {exc}") from exc

    @classmethod
    def load(
        cls,
        index_dir: Path,
        embedder: Embedder,
        *,
        rrf_k: int = 60,
        expected_fingerprint: str | None = None,
    ) -> "HybridIndex":
        """Load a persisted index, rejecting stale or incompatible artifacts."""
        directory = Path(index_dir)
        metadata_path = directory / METADATA_FILENAME
        faiss_path = directory / INDEX_FILENAME
        if not metadata_path.is_file() or not faiss_path.is_file():
            raise FileNotFoundError(f"No persisted index found in {directory}.")

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IndexCompatibilityError(f"Index metadata is unreadable: {exc}") from exc
        if not isinstance(metadata, dict):
            raise IndexCompatibilityError("Index metadata has an unexpected format.")
        if metadata.get("format_version") != INDEX_FORMAT_VERSION:
            raise IndexCompatibilityError("Index format version changed; rebuild required.")
        if metadata.get("embedding_model") != embedder.model_name:
            raise IndexCompatibilityError(
                "Index was built with embedding model "
                f"{metadata.get('embedding_model')!r}, expected {embedder.model_name!r}."
            )
        if expected_fingerprint is not None and metadata.get("fingerprint") != expected_fingerprint:
            raise IndexCompatibilityError("Manuals or chunking settings changed; rebuild required.")

        raw_chunks = metadata.get("chunks")
        if not isinstance(raw_chunks, list) or not raw_chunks:
            raise IndexCompatibilityError("Index metadata contains no chunks.")
        try:
            chunks = [Chunk.from_dict(item) for item in raw_chunks]
        except (KeyError, TypeError, ValueError) as exc:
            raise IndexCompatibilityError(f"Index chunk metadata is invalid: {exc}") from exc
        if int(metadata.get("chunk_count", -1)) != len(chunks):
            raise IndexCompatibilityError("Index chunk count does not match metadata.")

        try:
            faiss_index = faiss.read_index(str(faiss_path))
        except Exception as exc:
            raise IndexCompatibilityError(f"Could not read FAISS index: {exc}") from exc
        if int(faiss_index.ntotal) != len(chunks):
            raise IndexCompatibilityError(
                f"FAISS index has {faiss_index.ntotal} vectors for {len(chunks)} chunks."
            )
        if int(metadata.get("dimension", -1)) != int(faiss_index.d):
            raise IndexCompatibilityError("FAISS index dimension does not match metadata.")

        return cls(
            chunks,
            bm25=_build_bm25(chunks),
            faiss_index=faiss_index,
            embedder=embedder,
            index_dir=directory,
            rrf_k=rrf_k,
            fingerprint=str(metadata.get("fingerprint", "")),
        )

    @classmethod
    def load_or_build(
        cls,
        manuals_dir: Path,
        index_dir: Path,
        embedder: Embedder,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 160,
        rrf_k: int = 60,
        force_rebuild: bool = False,
    ) -> "HybridIndex":
        """Reuse a valid cached index, otherwise build and persist a fresh one."""
        directory = Path(index_dir)
        if not force_rebuild:
            try:
                fingerprint = corpus_fingerprint(
                    manuals_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
                index = cls.load(
                    directory,
                    embedder,
                    rrf_k=rrf_k,
                    expected_fingerprint=fingerprint,
                )
                logger.info("Loaded cached hybrid index from %s", directory)
                return index
            except (FileNotFoundError, IndexCompatibilityError, IngestError) as exc:
                logger.info("Rebuilding hybrid index (%s)", exc)
            except Exception as exc:
                # Corrupt cache files should not stop the app from starting.
                logger.warning("Cached index was unusable (%s); rebuilding", exc)

        return cls.build(
            manuals_dir,
            directory,
            embedder,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            rrf_k=rrf_k,
            persist=True,
        )
