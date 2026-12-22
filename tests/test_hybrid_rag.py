"""Tests for the hybrid RAG pipeline (no network or real API calls required)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import evaluate_retrieval  # noqa: E402
from src.config import Settings  # noqa: E402
from src.generator import (  # noqa: E402
    GenerationResult,
    GeneratorAuthError,
    GeneratorError,
    GeneratorTimeoutError,
    GeminiGenerator,
    MissingAPIKeyError,
    RateLimitError,
    SourcePassage,
    missing_api_key_message,
    translate_gemini_error,
)
from src.hybrid_index import (  # noqa: E402
    HybridIndex,
    IndexBuildError,
    IndexCompatibilityError,
    SentenceTransformerEmbedder,
)
from src.ingest import load_chunks, manual_files, parse_markdown_sections, split_text  # noqa: E402
from src.manual_store import (  # noqa: E402
    MAX_MANUAL_BYTES,
    ManualFileError,
    delete_manual_file,
    list_manual_files,
    normalise_manual_filename,
    read_manual_file,
    save_manual_file,
)
from src.pipeline import RAGPipeline, RAGResult, load_demo_queries  # noqa: E402
from src.text_utils import INSUFFICIENT_CONTEXT, search_tokens, tokenize  # noqa: E402
from src.verifier import (  # noqa: E402
    STATUS_ABSTAINED,
    STATUS_PARTIAL,
    STATUS_UNVERIFIED,
    STATUS_VERIFIED,
    CitationVerifier,
    split_sentences,
)

MANUALS_DIR = ROOT / "data" / "manuals"
DEMO_QUERIES_PATH = ROOT / "eval" / "demo_queries.json"
EXPECTED_SOURCES = {
    "inverter_fault_guide.md",
    "esp32_pinout_reference.md",
    "router_ospf_troubleshooting.md",
}

_ENV_KEYS = [
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_TIMEOUT_SECONDS",
    "GEMINI_MAX_OUTPUT_TOKENS",
    "GEMINI_TEMPERATURE",
    "EMBEDDING_MODEL",
    "MANUALS_DIR",
    "INDEX_DIR",
    "RAG_TOP_K",
    "RAG_CANDIDATE_K",
    "RAG_CHUNK_SIZE",
    "RAG_CHUNK_OVERLAP",
    "RAG_RRF_K",
    "VERIFICATION_THRESHOLD",
    "MAX_REPAIR_ATTEMPTS",
]


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep developer env vars from leaking into config tests."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder used instead of MiniLM in tests."""

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension
        self.model_name = f"hashing-test-{dimension}"

    def encode(
        self, texts: Sequence[str], normalize_embeddings: bool = True
    ) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in search_tokens(text):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest, "big") % self.dimension
                matrix[row, bucket] += 1.0
            if normalize_embeddings:
                norm = float(np.linalg.norm(matrix[row]))
                if norm > 0:
                    matrix[row] /= norm
        return np.ascontiguousarray(matrix, dtype=np.float32)


class FakeGenerator:
    """Scripted generator that records prompts and returns prepared drafts."""

    model = "fake-gemini"

    def __init__(self, answers: Sequence[str | Exception]) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        query: str,
        passages: Sequence[SourcePassage],
        *,
        previous_answer: str | None = None,
        feedback: str | None = None,
    ) -> GenerationResult:
        self.calls.append(
            {
                "query": query,
                "passages": list(passages),
                "previous_answer": previous_answer,
                "feedback": feedback,
            }
        )
        if not self.answers:
            raise AssertionError("FakeGenerator ran out of scripted answers")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return GenerationResult(answer=answer, model=self.model, latency_seconds=0.01)


@pytest.fixture(scope="module")
def hashing_embedder() -> HashingEmbedder:
    return HashingEmbedder(512)


@pytest.fixture(scope="module")
def built_index(tmp_path_factory: pytest.TempPathFactory, hashing_embedder: HashingEmbedder) -> HybridIndex:
    index_dir = tmp_path_factory.mktemp("hybrid-index")
    return HybridIndex.build(
        MANUALS_DIR,
        index_dir,
        hashing_embedder,
        chunk_size=1000,
        chunk_overlap=160,
        rrf_k=60,
    )


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "gemini_api_key": None,
        "gemini_model": "gemini-3.5-flash-lite",
        "embedding_model": "all-MiniLM-L6-v2",
        "manuals_dir": MANUALS_DIR,
        "index_dir": tmp_path / "index",
        "top_k": 5,
        "candidate_k": 12,
        "chunk_size": 1000,
        "chunk_overlap": 160,
        "rrf_k": 60,
        "verification_threshold": 0.45,
        "max_repair_attempts": 1,
        "request_timeout_seconds": 10.0,
        "max_output_tokens": 1024,
        "temperature": 0.1,
    }
    values.update(overrides)
    return Settings(**values)


# --------------------------------------------------------------------------- ingestion / text
def test_manuals_are_discovered_and_ingested() -> None:
    files = manual_files(MANUALS_DIR)
    assert {path.name for path in files} == EXPECTED_SOURCES

    chunks = load_chunks(MANUALS_DIR, chunk_size=1000, chunk_overlap=160)
    assert len(chunks) >= 20
    assert {chunk.source for chunk in chunks} == EXPECTED_SOURCES
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(len(chunk.text) <= 1000 for chunk in chunks)
    assert all(chunk.title and chunk.section for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))

    by_source: dict[str, str] = {source: "" for source in EXPECTED_SOURCES}
    for chunk in chunks:
        by_source[chunk.source] += "\n" + chunk.text
    assert "F01 trips when the instantaneous output current exceeds 200%" in by_source["inverter_fault_guide.md"]
    assert "GPIO34" in by_source["esp32_pinout_reference.md"]
    assert "EXSTART or EXCHANGE" in by_source["router_ospf_troubleshooting.md"]

    # Heading paths are preserved in section metadata.
    assert any(
        chunk.source == "inverter_fault_guide.md"
        and "Fault code reference" in chunk.section
        and "F01" in chunk.section
        for chunk in chunks
    )
    assert any(
        chunk.source == "router_ospf_troubleshooting.md"
        and "Neighbor stuck in EXSTART or EXCHANGE" in chunk.section
        for chunk in chunks
    )


def test_parse_markdown_sections_ignores_headings_inside_code_fences() -> None:
    markdown = """# Test Manual

## Overview

Intro text.

```text
# not a heading
## also not a heading
```

## Real Section

Body text.

### Subsection

More detail.
"""
    title, sections = parse_markdown_sections(markdown, "Fallback")
    assert title == "Test Manual"
    section_names = [name for name, _ in sections]
    assert section_names == ["Overview", "Real Section", "Real Section > Subsection"]
    assert "# not a heading" in sections[0][1]
    assert "More detail." in sections[2][1]


def test_split_text_produces_bounded_overlapping_chunks() -> None:
    text = " ".join(f"token{i:03d}" for i in range(500))
    pieces = split_text(text, chunk_size=500, chunk_overlap=100)
    assert len(pieces) > 3
    assert all(0 < len(piece) <= 500 for piece in pieces)
    assert pieces[0].startswith("token000")
    assert pieces[-1].endswith("token499")
    # Adjacent chunks overlap and no token in the middle is lost.
    for left, right in zip(pieces, pieces[1:]):
        shared = set(left.split()) & set(right.split())
        assert shared
    tokens_seen = {token for piece in pieces for token in piece.split()}
    assert tokens_seen == {f"token{i:03d}" for i in range(500)}
    assert split_text("short", chunk_size=500, chunk_overlap=100) == ["short"]
    with pytest.raises(ValueError):
        split_text("text", chunk_size=100, chunk_overlap=100)


def test_tokenize_preserves_numbers_and_splits_identifiers() -> None:
    assert tokenize("GPIO34 / 3.3 V, F01.") == ["gpio", "34", "3.3", "v", "f", "01"]
    assert search_tokens("How do I reset the F01 fault?") == ["reset", "f", "01", "fault"]
    assert search_tokens("no not never") == ["no", "not", "never"]


# --------------------------------------------------------------------------- hybrid index
def test_hybrid_index_build_search_and_fusion(built_index: HybridIndex) -> None:
    stats = built_index.stats()
    assert stats["document_count"] == 3
    assert stats["dimension"] == 512
    assert stats["embedding_model"] == "hashing-test-512"
    assert stats["chunk_count"] == len(built_index.chunks)

    results = built_index.search(
        "F01 overcurrent causes megger diagnosis", top_k=5, k=12
    )
    assert len(results) == 5
    assert results[0].chunk.source == "inverter_fault_guide.md"
    assert "F01" in results[0].chunk.text or "overcurrent" in results[0].chunk.text.lower()
    assert results[0].rank == 1
    assert results[0].lexical_rank is not None
    assert results[0].dense_rank is not None
    assert results[0].fused_score == pytest.approx(
        1.0 / (60 + results[0].lexical_rank) + 1.0 / (60 + results[0].dense_rank)
    )
    assert [r.rank for r in results] == [1, 2, 3, 4, 5]
    assert [r.fused_score for r in results] == sorted(
        (r.fused_score for r in results), reverse=True
    )
    assert all(r.chunk.chunk_id for r in results)

    with pytest.raises(ValueError):
        built_index.search("   ")
    with pytest.raises(ValueError):
        built_index.search("fault", top_k=0)


def test_every_demo_query_retrieves_expected_source_and_terms(
    built_index: HybridIndex, tmp_path: Path
) -> None:
    settings = make_settings(tmp_path)
    pipeline = RAGPipeline(
        settings=settings,
        embedder=built_index.embedder,
        index=built_index,
    )
    queries = load_demo_queries(DEMO_QUERIES_PATH)
    report = evaluate_retrieval(pipeline, queries, top_k=5)
    assert report["total"] == len(queries) == 14
    assert report["source_hits"] == report["total"], [
        row for row in report["rows"] if not row["source_hit"]
    ]
    assert report["term_hits"] == report["total"], [
        row for row in report["rows"] if not row["terms_hit"]
    ]
    assert report["passed"] == report["total"]


def test_index_persistence_load_and_stale_rebuild(
    tmp_path: Path, hashing_embedder: HashingEmbedder
) -> None:
    index_dir = tmp_path / "index"
    built = HybridIndex.build(
        MANUALS_DIR, index_dir, hashing_embedder, chunk_size=1000, chunk_overlap=160
    )
    assert (index_dir / "index.faiss").is_file()
    assert (index_dir / "metadata.json").is_file()

    loaded = HybridIndex.load(
        index_dir,
        hashing_embedder,
        expected_fingerprint=built.fingerprint,
    )
    assert loaded.fingerprint == built.fingerprint
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in built.chunks]
    query = "Why are OSPF neighbors stuck in EXSTART?"
    assert loaded.search(query, top_k=3)[0].chunk.chunk_id == built.search(
        query, top_k=3
    )[0].chunk.chunk_id

    # Loading via load_or_build reuses the cache.
    reused = HybridIndex.load_or_build(
        MANUALS_DIR, index_dir, hashing_embedder, chunk_size=1000, chunk_overlap=160
    )
    assert reused.fingerprint == built.fingerprint

    # Changing a manual invalidates the persisted index and triggers a rebuild.
    manuals_copy = tmp_path / "manuals"
    shutil.copytree(MANUALS_DIR, manuals_copy)
    changed_dir = tmp_path / "changed-index"
    first = HybridIndex.load_or_build(
        manuals_copy, changed_dir, hashing_embedder, chunk_size=1000, chunk_overlap=160
    )
    with (manuals_copy / "inverter_fault_guide.md").open("a", encoding="utf-8") as handle:
        handle.write("\n\n### F09 — Added test section\n\nA newly added troubleshooting note.\n")
    rebuilt = HybridIndex.load_or_build(
        manuals_copy, changed_dir, hashing_embedder, chunk_size=1000, chunk_overlap=160
    )
    assert rebuilt.fingerprint != first.fingerprint
    assert len(rebuilt.chunks) >= len(first.chunks)
    assert any("Added test section" in chunk.section for chunk in rebuilt.chunks)

    # A wrong embedder does not silently reuse incompatible vectors.
    other_embedder = HashingEmbedder(512)
    other_embedder.model_name = "different-embedder"
    with pytest.raises(IndexCompatibilityError):
        HybridIndex.load(index_dir, other_embedder)

    # A corrupt cache is repaired by load_or_build.
    (index_dir / "metadata.json").write_text("{not json", encoding="utf-8")
    repaired = HybridIndex.load_or_build(
        MANUALS_DIR, index_dir, hashing_embedder, chunk_size=1000, chunk_overlap=160
    )
    assert repaired.fingerprint == built.fingerprint


def test_index_build_rejects_bad_embeddings(
    tmp_path: Path,
) -> None:
    class BadEmbedder:
        model_name = "bad"

        def encode(self, texts: Sequence[str], normalize_embeddings: bool = True) -> np.ndarray:
            return np.zeros((len(texts), 0), dtype=np.float32)

    with pytest.raises(IndexBuildError):
        HybridIndex.build(MANUALS_DIR, tmp_path / "bad", BadEmbedder())


# --------------------------------------------------------------------------- verifier
F01_PASSAGE = SourcePassage(
    citation_id="S1",
    chunk_id="test-f01",
    source="inverter_fault_guide.md",
    section="Fault code reference > F01 — Output overcurrent",
    text=(
        "F01 trips when the instantaneous output current exceeds 200% of the drive "
        "rated current for 2 ms, or when the current remains above 150% for 10 seconds. "
        "If F01 reappears at zero speed immediately after power-up with no motor connected, "
        "the IGBT module has failed and the drive must be replaced."
    ),
)
F02_PASSAGE = SourcePassage(
    citation_id="S2",
    chunk_id="test-f02",
    source="inverter_fault_guide.md",
    section="Fault code reference > F02 — DC bus overvoltage",
    text=(
        "F02 trips when the DC bus exceeds 800 V DC on an AD-400-4 drive, or 400 V DC "
        "on an AD-400-2 drive. Connect the braking resistor between terminals +DC (P) and BR."
    ),
)
TEST_PASSAGES = (F01_PASSAGE, F02_PASSAGE)


def test_verifier_accepts_fully_cited_grounded_answer() -> None:
    answer = (
        "F01 trips when output current exceeds 200% of rated current for 2 ms [S1]. "
        "If F01 reappears at zero speed on power-up, the IGBT module has failed [S1]."
    )
    report = CitationVerifier(threshold=0.45).verify(answer, TEST_PASSAGES)
    assert report.status == STATUS_VERIFIED
    assert report.passed is True
    assert report.total_claims == 2
    assert report.supported_claims == 2
    assert report.citation_coverage == 1.0
    assert report.issues == ()
    assert all(claim.supported for claim in report.claims)
    assert all(claim.numeric_supported for claim in report.claims)


def test_verifier_accepts_bullets_multiple_citations_and_citation_after_period() -> None:
    verifier = CitationVerifier(threshold=0.45)
    bullets = (
        "- F01 trips when output current exceeds 200% of rated current for 2 ms [S1].\n"
        "- F02 trips above 800 V DC on an AD-400-4 [S1, S2].\n"
        "- Connect the braking resistor between +DC and BR [S2]."
    )
    report = verifier.verify(bullets, TEST_PASSAGES)
    assert report.status == STATUS_VERIFIED
    assert report.total_claims == 3
    assert report.claims[1].citation_ids == ("S1", "S2")

    after_period = (
        "F01 trips when output current exceeds 200% of rated current for 2 ms. [S1] "
        "If F01 reappears at zero speed on power-up, the IGBT module has failed [S1]."
    )
    report_after = verifier.verify(after_period, TEST_PASSAGES)
    assert report_after.status == STATUS_VERIFIED
    assert report_after.total_claims == 2


def test_verifier_flags_uncited_unknown_number_and_low_overlap_claims() -> None:
    verifier = CitationVerifier(threshold=0.45)

    mixed = (
        "F01 trips when output current exceeds 200% of rated current for 2 ms [S1]. "
        "It is always caused by a loose cable."
    )
    report = verifier.verify(mixed, TEST_PASSAGES)
    assert report.status == STATUS_PARTIAL
    assert report.passed is False
    assert report.supported_claims == 1
    assert report.total_claims == 2
    assert "No citation marker" in report.claims[1].reason
    assert "Claim 2" in report.feedback()

    wrong_id = "F01 trips when output current exceeds 200% of rated current for 2 ms [S9]."
    report_wrong_id = verifier.verify(wrong_id, TEST_PASSAGES)
    assert report_wrong_id.status == STATUS_UNVERIFIED
    assert report_wrong_id.claims[0].invalid_citations == ("S9",)
    assert "do not exist" in report_wrong_id.claims[0].reason

    wrong_number = "F01 trips when output current exceeds 300% of rated current for 2 ms [S1]."
    report_number = verifier.verify(wrong_number, TEST_PASSAGES)
    assert report_number.status == STATUS_UNVERIFIED
    assert report_number.claims[0].numeric_supported is False
    assert report_number.claims[0].support_score > 0.45
    assert report_number.claims[0].missing_numbers == ("300",)
    assert "Number(s) 300" in report_number.claims[0].reason

    low_overlap = "The drive should be painted blue [S1]."
    report_overlap = verifier.verify(low_overlap, TEST_PASSAGES)
    assert report_overlap.status == STATUS_UNVERIFIED
    assert report_overlap.claims[0].support_score < 0.45
    assert "minimum is 45%" in report_overlap.claims[0].reason


def test_verifier_handles_abstention_empty_and_text_without_claims() -> None:
    verifier = CitationVerifier()
    abstained = verifier.verify(INSUFFICIENT_CONTEXT, TEST_PASSAGES)
    assert abstained.status == STATUS_ABSTAINED
    assert abstained.passed is True
    assert abstained.total_claims == 0

    empty = verifier.verify("   ", TEST_PASSAGES)
    assert empty.status == STATUS_UNVERIFIED
    assert empty.passed is False
    assert "empty" in empty.issues[0].lower()

    citations_only = verifier.verify("[S1]", TEST_PASSAGES)
    assert citations_only.status == STATUS_UNVERIFIED
    assert citations_only.passed is False
    assert citations_only.total_claims == 0

    with pytest.raises(ValueError):
        CitationVerifier(threshold=1.5)
    with pytest.raises(ValueError):
        verifier.verify("Answer [S1].", (F01_PASSAGE, F01_PASSAGE))


def test_sentence_splitter_handles_decimals_and_abbreviations() -> None:
    sentence = "Use 4.7 kΩ, e.g. GPIO21, for SDA [S1]. Then connect SCL to GPIO22 [S1]."
    parts = split_sentences(sentence)
    assert len(parts) == 2
    assert "4.7 kΩ" in parts[0]
    assert "e.g. GPIO21" in parts[0]
    assert parts[1].startswith("Then connect")

    decimal = split_sentences("Use GPIO21 at 3.3 V [S1]. Next step [S1].")
    assert len(decimal) == 2
    assert "3.3 V" in decimal[0]

    trailing_citation = split_sentences("First claim. [S1] Second claim [S1].")
    assert trailing_citation == ["First claim. [S1]", "Second claim [S1]."]


# --------------------------------------------------------------------------- generator errors
class FakeAPIError(Exception):
    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def test_translate_gemini_errors() -> None:
    timeout = translate_gemini_error(
        TimeoutError("request timed out"), timeout_seconds=12, model="gemini-3.5-flash-lite"
    )
    assert isinstance(timeout, GeneratorTimeoutError)
    assert "12" in str(timeout)

    limited = translate_gemini_error(
        FakeAPIError("Quota exceeded", code=429, status="RESOURCE_EXHAUSTED"),
        timeout_seconds=10,
        model="gemini-3.5-flash-lite",
    )
    assert isinstance(limited, RateLimitError)
    assert "GEMINI_MODEL" in str(limited)

    auth = translate_gemini_error(
        FakeAPIError("API key not valid. Please pass a valid API key.", code=400, status="INVALID_ARGUMENT"),
        timeout_seconds=10,
        model="gemini-3.5-flash-lite",
    )
    assert isinstance(auth, GeneratorAuthError)
    assert "GEMINI_API_KEY" in str(auth)

    missing_model = translate_gemini_error(
        FakeAPIError("models/unknown-model is not found for API version v1beta", code=404, status="NOT_FOUND"),
        timeout_seconds=10,
        model="unknown-model",
    )
    assert type(missing_model) is GeneratorError
    assert "GEMINI_MODEL" in str(missing_model)

    unavailable = translate_gemini_error(
        FakeAPIError("The service is temporarily unavailable", code=503, status="UNAVAILABLE"),
        timeout_seconds=10,
        model="gemini-3.5-flash-lite",
    )
    assert type(unavailable) is GeneratorError
    assert "temporarily unavailable" in str(unavailable)


def test_gemini_generator_requires_key_and_initialises_sdk_client() -> None:
    with pytest.raises(MissingAPIKeyError) as info:
        GeminiGenerator(api_key=None)
    assert "GEMINI_API_KEY" in str(info.value)
    assert "aistudio.google.com/apikey" in missing_api_key_message()

    with pytest.raises(MissingAPIKeyError):
        GeminiGenerator(api_key="   ")
    with pytest.raises(MissingAPIKeyError):
        GeminiGenerator(api_key="your_gemini_api_key_here")

    pytest.importorskip("google.genai")
    generator = GeminiGenerator(
        api_key="unit-test-only-not-a-real-key",
        model="gemini-3.5-flash-lite",
        timeout_seconds=5,
        max_output_tokens=512,
    )
    # Client construction validates our google-genai HttpOptions/config usage without a network call.
    client = generator._get_client()
    assert client is not None
    assert "unit-test-only-not-a-real-key" not in repr(generator)


def test_missing_key_pipeline_can_retrieve_but_not_generate(
    tmp_path: Path, hashing_embedder: HashingEmbedder, built_index: HybridIndex
) -> None:
    pipeline = RAGPipeline(
        settings=make_settings(tmp_path, gemini_api_key=None),
        embedder=hashing_embedder,
        index=built_index,
    )
    assert pipeline.generator_configured is False
    results = pipeline.retrieve("Which GPIO pins are input-only on the ESP32?")
    assert results and results[0].chunk.source == "esp32_pinout_reference.md"
    with pytest.raises(MissingAPIKeyError):
        pipeline.answer("Which GPIO pins are input-only on the ESP32?")


# --------------------------------------------------------------------------- pipeline end-to-end
def make_pipeline(
    tmp_path: Path,
    built_index: HybridIndex,
    generator: Any,
    **overrides: Any,
) -> RAGPipeline:
    return RAGPipeline(
        settings=make_settings(tmp_path, **overrides),
        embedder=built_index.embedder,
        index=built_index,
        generator=generator,
    )


def test_pipeline_returns_verified_result_on_first_attempt(
    tmp_path: Path, built_index: HybridIndex
) -> None:
    answer = (
        "F01 trips when output current exceeds 200% of rated current for 2 ms [S1]. "
        "If F01 reappears at zero speed on power-up, the IGBT module has failed [S1]."
    )
    generator = FakeGenerator([answer])
    pipeline = make_pipeline(tmp_path, built_index, generator)

    result = pipeline.answer("What causes F01 overcurrent and how do I diagnose it?")
    assert isinstance(result, RAGResult)
    assert result.status == STATUS_VERIFIED
    assert result.verified is True
    assert result.attempts == 1
    assert len(generator.calls) == 1
    assert generator.calls[0]["previous_answer"] is None
    assert generator.calls[0]["feedback"] is None
    assert result.sources and result.sources[0]["citation_id"] == "S1"
    assert result.sources[0]["source"] == "inverter_fault_guide.md"
    assert "F01" in result.sources[0]["section"]
    assert result.answer == answer
    payload = result.to_dict()
    assert payload["verification"]["status"] == STATUS_VERIFIED
    assert payload["sources"][0]["citation_id"] == "S1"
    json.dumps(payload)


def test_pipeline_repairs_a_failed_citation_draft(
    tmp_path: Path, built_index: HybridIndex
) -> None:
    failed_draft = "F01 is an overcurrent fault."
    repaired_draft = (
        "F01 trips when output current exceeds 200% of rated current for 2 ms [S1]."
    )
    generator = FakeGenerator([failed_draft, repaired_draft])
    pipeline = make_pipeline(tmp_path, built_index, generator)

    result = pipeline.answer("What causes F01?")
    assert result.status == STATUS_VERIFIED
    assert result.verified is True
    assert result.attempts == 2
    assert result.answer == repaired_draft
    assert len(generator.calls) == 2
    assert generator.calls[1]["previous_answer"] == failed_draft
    assert "No citation marker" in generator.calls[1]["feedback"]
    assert "INSUFFICIENT_CONTEXT" in generator.calls[1]["feedback"]


def test_pipeline_keeps_better_draft_when_repair_is_worse(
    tmp_path: Path, built_index: HybridIndex
) -> None:
    partial_draft = (
        "F01 trips when output current exceeds 200% of rated current for 2 ms [S1]. "
        "It is always caused by a loose cable."
    )
    worse_draft = "F01 is a fault."
    generator = FakeGenerator([partial_draft, worse_draft])
    pipeline = make_pipeline(tmp_path, built_index, generator)

    result = pipeline.answer("What causes F01?")
    assert result.attempts == 2
    assert result.status == STATUS_PARTIAL
    assert result.verified is False
    assert result.answer == partial_draft
    assert result.verification.supported_claims == 1


def test_pipeline_can_disable_repair(
    tmp_path: Path, built_index: HybridIndex
) -> None:
    generator = FakeGenerator(["F01 is an overcurrent fault."])
    pipeline = make_pipeline(tmp_path, built_index, generator)
    result = pipeline.answer("What causes F01?", max_repair_attempts=0)
    assert result.status == STATUS_UNVERIFIED
    assert result.attempts == 1
    assert len(generator.calls) == 1


def test_pipeline_abstention_and_abstaining_repair(
    tmp_path: Path, built_index: HybridIndex
) -> None:
    generator = FakeGenerator([INSUFFICIENT_CONTEXT])
    pipeline = make_pipeline(tmp_path, built_index, generator)
    result = pipeline.answer("What is the meaning of life?")
    assert result.status == STATUS_ABSTAINED
    assert result.verified is True
    assert result.answer == INSUFFICIENT_CONTEXT
    assert result.attempts == 1

    # A failed draft repaired into an honest abstention should end as abstained.
    generator_two = FakeGenerator(["The answer is 42.", INSUFFICIENT_CONTEXT])
    pipeline_two = make_pipeline(tmp_path, built_index, generator_two)
    result_two = pipeline_two.answer("What is the meaning of life?")
    assert result_two.status == STATUS_ABSTAINED
    assert result_two.answer == INSUFFICIENT_CONTEXT
    assert result_two.attempts == 2


def test_pipeline_propagates_generator_errors_and_validates_queries(
    tmp_path: Path, built_index: HybridIndex
) -> None:
    generator = FakeGenerator([RateLimitError("quota reached")])
    pipeline = make_pipeline(tmp_path, built_index, generator)
    with pytest.raises(RateLimitError):
        pipeline.answer("What causes F01?")
    with pytest.raises(ValueError):
        pipeline.answer("   ")
    with pytest.raises(ValueError):
        pipeline.retrieve("")

    retry_generator = FakeGenerator(["No citation here.", GeneratorError("repair failed")])
    retry_pipeline = make_pipeline(tmp_path, built_index, retry_generator)
    with pytest.raises(GeneratorError, match="repair failed"):
        retry_pipeline.answer("What causes F01?")
    assert len(retry_generator.calls) == 2


def test_pipeline_rebuild_index_updates_index(
    tmp_path: Path, hashing_embedder: HashingEmbedder, built_index: HybridIndex
) -> None:
    manuals_copy = tmp_path / "manuals"
    shutil.copytree(MANUALS_DIR, manuals_copy)
    settings = make_settings(
        tmp_path,
        manuals_dir=manuals_copy,
        index_dir=tmp_path / "new-index",
        top_k=4,
        candidate_k=8,
    )
    pipeline = RAGPipeline(
        settings=settings,
        embedder=hashing_embedder,
        generator=FakeGenerator([]),
    )
    initial_chunks = pipeline.index_stats()["chunk_count"]
    assert (tmp_path / "new-index" / "index.faiss").is_file()
    with (manuals_copy / "esp32_pinout_reference.md").open("a", encoding="utf-8") as handle:
        handle.write("\n\n## Extra bring-up note\n\nA unique new note about GPIO4 testing.\n")
    stats = pipeline.rebuild_index()
    assert stats["chunk_count"] > initial_chunks
    results = pipeline.retrieve("unique new note GPIO4 testing", top_k=4)
    assert any("Extra bring-up note" in item.chunk.section for item in results)


# --------------------------------------------------------------------------- configuration / SDK
def test_settings_load_from_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=test-key-from-dotenv",
                "GEMINI_MODEL=gemini-flash-latest",
                "RAG_TOP_K=3",
                "RAG_CANDIDATE_K=9",
                "RAG_CHUNK_SIZE=800",
                "RAG_CHUNK_OVERLAP=120",
                "RAG_RRF_K=50",
                "VERIFICATION_THRESHOLD=0.5",
                "MAX_REPAIR_ATTEMPTS=2",
                "GEMINI_TIMEOUT_SECONDS=12.5",
                "GEMINI_MAX_OUTPUT_TOKENS=1500",
                "GEMINI_TEMPERATURE=0.2",
            ]
        ),
        encoding="utf-8",
    )
    settings = Settings.from_env(env_file=env_file)
    assert settings.gemini_api_key == "test-key-from-dotenv"
    assert settings.gemini_configured is True
    assert settings.gemini_model == "gemini-flash-latest"
    assert settings.top_k == 3
    assert settings.candidate_k == 9
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 120
    assert settings.rrf_k == 50
    assert settings.verification_threshold == 0.5
    assert settings.max_repair_attempts == 2
    assert settings.request_timeout_seconds == 12.5
    assert settings.max_output_tokens == 1500
    assert settings.temperature == 0.2
    public = settings.public_dict()
    assert "gemini_api_key" not in public
    assert "test-key-from-dotenv" not in json.dumps(public)


def test_settings_defaults_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings.from_env(env_file=tmp_path / "missing.env")
    assert settings.gemini_api_key is None
    assert settings.gemini_configured is False
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "all-MiniLM-L6-v2"
    assert settings.top_k == 5
    assert settings.candidate_k == 12
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 160
    assert settings.verification_threshold == pytest.approx(0.45)
    assert settings.max_repair_attempts == 1
    assert Settings(gemini_api_key="your_gemini_api_key_here").gemini_api_key is None

    monkeypatch.setenv("RAG_TOP_K", "0")
    with pytest.raises(ValueError, match="RAG_TOP_K"):
        Settings.from_env(env_file=tmp_path / "missing.env")

    monkeypatch.setenv("RAG_TOP_K", "10")
    monkeypatch.setenv("RAG_CANDIDATE_K", "5")
    with pytest.raises(ValueError, match="RAG_CANDIDATE_K"):
        Settings.from_env(env_file=tmp_path / "missing.env")

    monkeypatch.delenv("RAG_TOP_K")
    monkeypatch.delenv("RAG_CANDIDATE_K")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "1000")
    with pytest.raises(ValueError, match="RAG_CHUNK_OVERLAP"):
        Settings.from_env(env_file=tmp_path / "missing.env")

    monkeypatch.delenv("RAG_CHUNK_OVERLAP")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="GEMINI_TIMEOUT_SECONDS"):
        Settings.from_env(env_file=tmp_path / "missing.env")


def test_embedding_model_configuration_reaches_real_wrapper() -> None:
    embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    assert embedder.model_name == "all-MiniLM-L6-v2"
    # Loading is lazy: constructing the wrapper must not download or load weights.
    assert embedder._model is None


# --------------------------------------------------------------------------- manual file management
def test_manual_store_add_view_overwrite_remove(tmp_path: Path) -> None:
    manuals = tmp_path / "manuals"
    assert list_manual_files(manuals) == []

    note = "# Note\n\n## Torque\n\nTighten to 12 N·m.\n"
    saved = save_manual_file(manuals, "note.md", note)
    assert saved.name == "note.md"
    assert saved.size_bytes == len(note.encode("utf-8"))
    assert saved.modified_label
    assert read_manual_file(manuals, "note.md") == note

    with pytest.raises(ManualFileError, match="already exists"):
        save_manual_file(manuals, "note.md", "# Changed")
    assert read_manual_file(manuals, "note.md") == note

    changed = "# Note\n\n## Torque\n\nTighten to 14 N·m.\n"
    save_manual_file(manuals, "note.md", changed.encode("utf-8"), overwrite=True)
    assert read_manual_file(manuals, "note.md") == changed

    save_manual_file(manuals, "specs.txt", "Plain text spec.")
    files = list_manual_files(manuals)
    assert [item.name for item in files] == ["note.md", "specs.txt"]
    assert all(item.size_bytes > 0 for item in files)

    delete_manual_file(manuals, "specs.txt")
    assert [item.name for item in list_manual_files(manuals)] == ["note.md"]
    with pytest.raises(ManualFileError, match="At least one"):
        delete_manual_file(manuals, "note.md")
    assert [item.name for item in list_manual_files(manuals)] == ["note.md"]

    with pytest.raises(ManualFileError, match="does not exist"):
        read_manual_file(manuals, "missing.md")


def test_manual_store_validates_names_content_and_size(tmp_path: Path) -> None:
    manuals = tmp_path / "manuals"
    assert normalise_manual_filename("folder/sub/Guide v2.MD") == "Guide v2.MD"
    assert normalise_manual_filename("../../escape.md") == "escape.md"
    for bad in ["", "   ", ".hidden.md", "bad?.md", "no_extension", "file.pdf", "x" * 121 + ".md"]:
        with pytest.raises(ManualFileError):
            normalise_manual_filename(bad)

    saved = save_manual_file(manuals, "../../escape.md", "# Safe\n\nBody.")
    assert saved.name == "escape.md"
    assert (manuals / "escape.md").is_file()
    assert not (tmp_path / "escape.md").exists()

    with pytest.raises(ManualFileError, match="UTF-8"):
        save_manual_file(manuals, "binary.md", b"\xff\xfe\x00")
    with pytest.raises(ManualFileError, match="empty"):
        save_manual_file(manuals, "empty.md", " \n\t ")
    with pytest.raises(ManualFileError, match="too large"):
        save_manual_file(manuals, "big.md", b"a" * (MAX_MANUAL_BYTES + 1))
    assert not (manuals / "big.md").exists()

    (manuals / "image.png").write_bytes(b"png")
    (manuals / "readme.pdf").write_bytes(b"pdf")
    (manuals / ".hidden.md").write_text("# Hidden", encoding="utf-8")
    assert [item.name for item in list_manual_files(manuals)] == ["escape.md"]

    with pytest.raises(ManualFileError, match="does not exist"):
        delete_manual_file(manuals, "missing.md")


def test_saved_manual_is_searchable_after_index_rebuild(
    tmp_path: Path, hashing_embedder: HashingEmbedder
) -> None:
    manuals = tmp_path / "manuals"
    shutil.copytree(MANUALS_DIR, manuals)
    settings = make_settings(
        tmp_path,
        manuals_dir=manuals,
        index_dir=tmp_path / "idx",
        top_k=3,
        candidate_k=8,
    )
    pipeline = RAGPipeline(
        settings=settings,
        embedder=hashing_embedder,
        generator=FakeGenerator([]),
    )
    save_manual_file(
        manuals,
        "solar_charger.md",
        "# Solar Charger SC-20\n\n## Absorption stage\n\n"
        "Absorption mode holds the bus at 57.6 V for 30 minutes.\n",
    )
    stats = pipeline.rebuild_index()
    assert stats["document_count"] == 4
    results = pipeline.retrieve("What voltage does absorption mode hold on the SC-20?", top_k=3)
    assert results[0].chunk.source == "solar_charger.md"

    delete_manual_file(manuals, "solar_charger.md")
    stats_after = pipeline.rebuild_index()
    assert stats_after["document_count"] == 3
    assert all(
        item.chunk.source != "solar_charger.md"
        for item in pipeline.retrieve("absorption mode 57.6 V", top_k=3)
    )
