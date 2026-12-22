"""End-to-end retrieval-augmented generation with a citation-verification repair loop."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings, load_settings
from .generator import (
    GeminiGenerator,
    GenerationResult,
    MissingAPIKeyError,
    SourcePassage,
    missing_api_key_message,
)
from .hybrid_index import Embedder, HybridIndex, RetrievedChunk, SentenceTransformerEmbedder
from .text_utils import INSUFFICIENT_CONTEXT
from .verifier import (
    STATUS_ABSTAINED,
    STATUS_PARTIAL,
    STATUS_UNVERIFIED,
    STATUS_VERIFIED,
    CitationVerifier,
    VerificationReport,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RAGResult:
    """A complete answer with its sources, verification report, and timings."""

    query: str
    answer: str
    model: str
    attempts: int
    sources: tuple[dict[str, Any], ...]
    verification: VerificationReport
    retrieval_seconds: float
    generation_seconds: float
    total_seconds: float

    @property
    def status(self) -> str:
        return self.verification.status

    @property
    def verified(self) -> bool:
        return self.verification.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "model": self.model,
            "attempts": self.attempts,
            "sources": list(self.sources),
            "verification": self.verification.to_dict(),
            "timings": {
                "retrieval_seconds": round(self.retrieval_seconds, 4),
                "generation_seconds": round(self.generation_seconds, 4),
                "total_seconds": round(self.total_seconds, 4),
            },
        }


def _report_quality(report: VerificationReport) -> tuple[int, float, float]:
    """Rank candidate drafts so a repair pass can never make the result worse."""
    if report.status == STATUS_VERIFIED:
        return (3, 1.0, 1.0)
    if report.status == STATUS_ABSTAINED:
        # An honest abstention is preferable to a draft with unsupported claims.
        return (2, 0.0, 0.0)
    if report.total_claims == 0:
        return (0, 0.0, 0.0)
    support_rate = report.supported_claims / report.total_claims
    mean_support = sum(claim.support_score for claim in report.claims) / report.total_claims
    tier = 1 if report.status == STATUS_PARTIAL else 0
    return (tier, support_rate, mean_support)


class RAGPipeline:
    """Retrieve -> generate -> verify -> (optional) repair -> verify."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        index: HybridIndex | None = None,
        generator: Any | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(
            self.settings.embedding_model
        )

        if index is not None:
            self.index = index
        else:
            self.index = HybridIndex.load_or_build(
                self.settings.manuals_dir,
                self.settings.index_dir,
                self.embedder,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                rrf_k=self.settings.rrf_k,
            )

        if generator is not None:
            self._generator: Any | None = generator
        else:
            try:
                self._generator = GeminiGenerator(
                    api_key=self.settings.gemini_api_key,
                    model=self.settings.gemini_model,
                    timeout_seconds=self.settings.request_timeout_seconds,
                    max_output_tokens=self.settings.max_output_tokens,
                    temperature=self.settings.temperature,
                )
            except MissingAPIKeyError:
                self._generator = None

        self.verifier = CitationVerifier(threshold=self.settings.verification_threshold)

    @property
    def generator_configured(self) -> bool:
        return self._generator is not None

    @property
    def uses_real_generator(self) -> bool:
        return isinstance(self._generator, GeminiGenerator)

    def _require_generator(self) -> Any:
        if self._generator is None:
            raise MissingAPIKeyError(missing_api_key_message())
        return self._generator

    def index_stats(self) -> dict[str, Any]:
        return self.index.stats()

    def rebuild_index(self) -> dict[str, Any]:
        """Force a rebuild from the manuals directory and persist it."""
        self.index = HybridIndex.build(
            self.settings.manuals_dir,
            self.settings.index_dir,
            self.embedder,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            rrf_k=self.settings.rrf_k,
            persist=True,
        )
        return self.index.stats()

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty.")
        k = self.settings.top_k if top_k is None else int(top_k)
        if k < 1:
            raise ValueError("top_k must be at least 1.")
        candidate_k = max(self.settings.candidate_k, k)
        return self.index.search(
            query.strip(), top_k=k, k=candidate_k
        )

    @staticmethod
    def _passages(retrieved: Sequence[RetrievedChunk]) -> list[SourcePassage]:
        return [
            SourcePassage(
                citation_id=f"S{rank}",
                chunk_id=item.chunk.chunk_id,
                source=item.chunk.source,
                section=item.chunk.section,
                text=item.chunk.text,
            )
            for rank, item in enumerate(retrieved, start=1)
        ]

    @staticmethod
    def _source_payloads(
        retrieved: Sequence[RetrievedChunk], passages: Sequence[SourcePassage]
    ) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "citation_id": passage.citation_id,
                "rank": item.rank,
                "source": item.chunk.source,
                "title": item.chunk.title,
                "section": item.chunk.section,
                "chunk_id": item.chunk.chunk_id,
                "text": item.chunk.text,
                "fused_score": round(item.fused_score, 6),
                "lexical_rank": item.lexical_rank,
                "dense_rank": item.dense_rank,
                "lexical_score": round(item.lexical_score, 4),
                "dense_score": round(item.dense_score, 4),
            }
            for item, passage in zip(retrieved, passages)
        )

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        *,
        max_repair_attempts: int | None = None,
    ) -> RAGResult:
        """Answer a question, verifying every claim and optionally repairing once."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty.")
        query = query.strip()
        wall_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        retrieved = self.retrieve(query, top_k=top_k)
        retrieval_seconds = time.perf_counter() - retrieval_start

        passages = self._passages(retrieved)
        source_payloads = self._source_payloads(retrieved, passages)

        if not passages:
            report = VerificationReport(
                status=STATUS_ABSTAINED,
                passed=True,
                total_claims=0,
                supported_claims=0,
                citation_coverage=0.0,
                threshold=self.verifier.threshold,
                claims=(),
                issues=("No passages were retrieved, so the assistant abstained.",),
            )
            total_seconds = time.perf_counter() - wall_start
            return RAGResult(
                query=query,
                answer=INSUFFICIENT_CONTEXT,
                model=self.settings.gemini_model,
                attempts=0,
                sources=(),
                verification=report,
                retrieval_seconds=retrieval_seconds,
                generation_seconds=0.0,
                total_seconds=total_seconds,
            )

        generator = self._require_generator()
        repair_budget = (
            self.settings.max_repair_attempts
            if max_repair_attempts is None
            else max(0, min(3, int(max_repair_attempts)))
        )

        attempts = 0
        generation_seconds = 0.0

        current: GenerationResult = generator.generate(query, passages)
        attempts += 1
        generation_seconds += current.latency_seconds
        report = self.verifier.verify(current.answer, passages)
        best_generation = current
        best_report = report
        best_quality = _report_quality(report)

        for _ in range(repair_budget):
            if report.passed or report.status == STATUS_ABSTAINED:
                break
            logger.info(
                "Citation verification status=%s (%d/%d claims); requesting repair",
                report.status,
                report.supported_claims,
                report.total_claims,
            )
            repaired: GenerationResult = generator.generate(
                query,
                passages,
                previous_answer=current.answer,
                feedback=report.feedback(),
            )
            attempts += 1
            generation_seconds += repaired.latency_seconds
            repaired_report = self.verifier.verify(repaired.answer, passages)
            repaired_quality = _report_quality(repaired_report)
            if repaired_quality >= best_quality:
                best_generation = repaired
                best_report = repaired_report
                best_quality = repaired_quality
            current, report = repaired, repaired_report

        total_seconds = time.perf_counter() - wall_start
        return RAGResult(
            query=query,
            answer=best_generation.answer,
            model=best_generation.model,
            attempts=attempts,
            sources=source_payloads,
            verification=best_report,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
            total_seconds=total_seconds,
        )


def load_demo_queries(path: str | Path) -> list[dict[str, Any]]:
    """Load the retrieval demo/evaluation queries."""
    import json

    file_path = Path(path)
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Demo query file not found: {file_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Demo query file is not valid JSON: {file_path}: {exc}") from exc

    items = data.get("queries") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError("Demo query file must contain a non-empty 'queries' list.")
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not str(item.get("query", "")).strip():
            raise ValueError(f"Demo query #{index} is missing a non-empty 'query'.")
        if not str(item.get("expected_source", "")).strip():
            raise ValueError(f"Demo query #{index} is missing 'expected_source'.")
    return items
