"""Deterministic citation verification for generated answers.

Each sentence in a draft answer is treated as a factual claim. A claim passes
when it carries at least one known source ID, all cited IDs exist, every
number in the claim also appears in the cited evidence, and enough of its
content terms are grounded in that evidence. This is a fast lexical/numeric
grounding check, not a natural-language entailment model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .generator import SourcePassage
from .text_utils import (
    INSUFFICIENT_CONTEXT,
    content_terms,
    is_numeric_token,
    numeric_tokens,
)

_CITATION_BODY = r"S\d+(?:\s*,\s*S\d+)*"
_CITATION_RE = re.compile(rf"\[\s*({_CITATION_BODY})\s*\]", re.IGNORECASE)
# A boundary is terminal punctuation, optionally followed by citation markers,
# then whitespace. The lookahead step below requires a new sentence to begin
# with a capital, digit, bracket, or markdown emphasis character.
_SENTENCE_BOUNDARY_RE = re.compile(
    rf"[.!?]+(?:\s*\[\s*{_CITATION_BODY}\s*\])*\s+", re.IGNORECASE
)
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "fig.", "no.")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:>\s*)?(?:[-*+•]|\d+[.)])\s+")
_ABSTENTION_RE = re.compile(
    r"^[\s`*_>#]*" + re.escape(INSUFFICIENT_CONTEXT) + r"[\s`*_.!]*$",
    re.IGNORECASE,
)

STATUS_VERIFIED = "verified"
STATUS_PARTIAL = "partial"
STATUS_UNVERIFIED = "unverified"
STATUS_ABSTAINED = "abstained"


@dataclass(frozen=True)
class ClaimVerification:
    sentence: str
    claim: str
    citation_ids: tuple[str, ...]
    valid_citations: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    support_score: float
    matched_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]
    missing_numbers: tuple[str, ...]
    numeric_supported: bool
    supported: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence": self.sentence,
            "claim": self.claim,
            "citation_ids": list(self.citation_ids),
            "valid_citations": list(self.valid_citations),
            "invalid_citations": list(self.invalid_citations),
            "support_score": round(self.support_score, 4),
            "matched_terms": list(self.matched_terms),
            "missing_terms": list(self.missing_terms),
            "missing_numbers": list(self.missing_numbers),
            "numeric_supported": self.numeric_supported,
            "supported": self.supported,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VerificationReport:
    status: str
    passed: bool
    total_claims: int
    supported_claims: int
    citation_coverage: float
    threshold: float
    claims: tuple[ClaimVerification, ...]
    issues: tuple[str, ...]

    @property
    def unsupported_claims(self) -> tuple[ClaimVerification, ...]:
        return tuple(claim for claim in self.claims if not claim.supported)

    def feedback(self) -> str:
        """Concise instructions sent back to the generator for a repair pass."""
        lines: list[str] = []
        if self.total_claims == 0 and self.status != STATUS_ABSTAINED:
            lines.append(
                "- The draft contained no verifiable cited sentences. Answer in complete "
                "sentences, with a valid [S#] citation in every factual sentence."
            )
        for index, claim in enumerate(self.claims, start=1):
            if not claim.supported:
                snippet = claim.claim or claim.sentence
                if len(snippet) > 180:
                    snippet = snippet[:177] + "..."
                lines.append(f"- Claim {index}: {snippet!r} -> {claim.reason}")
        if not lines:
            lines.append("- The answer was empty. Write a cited answer or abstain.")
        lines.append(
            "Every factual sentence needs at least one valid [S#] citation taken from "
            "the evidence, and all numbers and technical names must match the cited "
            f"passage. If the evidence is insufficient, reply exactly {INSUFFICIENT_CONTEXT}."
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed": self.passed,
            "total_claims": self.total_claims,
            "supported_claims": self.supported_claims,
            "citation_coverage": round(self.citation_coverage, 4),
            "threshold": self.threshold,
            "issues": list(self.issues),
            "claims": [claim.to_dict() for claim in self.claims],
        }


def _protect_abbreviations(text: str) -> str:
    for index, abbreviation in enumerate(_ABBREVIATIONS):
        token = f"\x00{index}\x00"
        text = re.sub(re.escape(abbreviation), token, text, flags=re.IGNORECASE)
    return text


def _restore_abbreviations(text: str) -> str:
    for index, abbreviation in enumerate(_ABBREVIATIONS):
        text = text.replace(f"\x00{index}\x00", abbreviation)
    return text


def split_sentences(line: str) -> list[str]:
    """Split one answer line into sentences without breaking decimals/abbreviations."""
    protected = _protect_abbreviations(line)
    pieces: list[str] = []
    start = 0
    length = len(protected)

    for match in _SENTENCE_BOUNDARY_RE.finditer(protected):
        boundary_end = match.end()
        if boundary_end >= length:
            continue
        next_char = protected[boundary_end]
        if next_char.isupper() or next_char.isdigit() or next_char in "[(*_`":
            piece = protected[start:match.end()].strip()
            if piece:
                pieces.append(piece)
            start = boundary_end

    tail = protected[start:].strip()
    if tail:
        pieces.append(tail)
    return [_restore_abbreviations(piece) for piece in pieces if piece]


def _strip_answer_lines(answer: str) -> list[str]:
    """Return clean candidate lines, dropping list markers and code fences."""
    lines: list[str] = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```") or line.startswith("~~~"):
            continue
        line = _BULLET_PREFIX_RE.sub("", line).strip()
        if line:
            lines.append(line)
    return lines


class CitationVerifier:
    """Verify that each claim is grounded in the sources it cites."""

    def __init__(self, threshold: float = 0.45) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        self.threshold = float(threshold)

    def verify(
        self, answer: str, passages: Sequence[SourcePassage]
    ) -> VerificationReport:
        answer = (answer or "").strip()
        if not answer:
            return VerificationReport(
                status=STATUS_UNVERIFIED,
                passed=False,
                total_claims=0,
                supported_claims=0,
                citation_coverage=0.0,
                threshold=self.threshold,
                claims=(),
                issues=("The generator returned an empty answer.",),
            )

        if _ABSTENTION_RE.fullmatch(answer):
            return VerificationReport(
                status=STATUS_ABSTAINED,
                passed=True,
                total_claims=0,
                supported_claims=0,
                citation_coverage=0.0,
                threshold=self.threshold,
                claims=(),
                issues=(
                    "The model abstained because the retrieved passages did not contain "
                    "enough evidence to answer.",
                ),
            )

        by_id: dict[str, SourcePassage] = {}
        for passage in passages:
            citation_id = passage.citation_id.strip().upper()
            if not re.fullmatch(r"S\d+", citation_id):
                raise ValueError(f"Invalid citation ID on passage: {passage.citation_id!r}")
            if citation_id in by_id:
                raise ValueError(f"Duplicate citation ID: {citation_id}")
            by_id[citation_id] = passage

        checks: list[ClaimVerification] = []
        for line in _strip_answer_lines(answer):
            for sentence in split_sentences(line):
                check = self._verify_sentence(sentence, by_id)
                if check is not None:
                    checks.append(check)

        return self._build_report(tuple(checks))

    def _verify_sentence(
        self, sentence: str, by_id: dict[str, SourcePassage]
    ) -> ClaimVerification | None:
        citation_ids: list[str] = []
        for match in _CITATION_RE.finditer(sentence):
            for raw_id in match.group(1).split(","):
                citation_id = raw_id.strip().upper()
                if citation_id and citation_id not in citation_ids:
                    citation_ids.append(citation_id)

        claim = re.sub(r"\s+", " ", _CITATION_RE.sub(" ", sentence)).strip()
        terms = content_terms(claim)
        if not terms:
            # A line containing only citation markers or punctuation is not a claim.
            return None

        valid = tuple(cid for cid in citation_ids if cid in by_id)
        invalid = tuple(cid for cid in citation_ids if cid not in by_id)
        claim_numbers = numeric_tokens(terms)

        if not citation_ids:
            return ClaimVerification(
                sentence=sentence,
                claim=claim,
                citation_ids=(),
                valid_citations=(),
                invalid_citations=(),
                support_score=0.0,
                matched_terms=(),
                missing_terms=tuple(terms),
                missing_numbers=tuple(sorted(claim_numbers)),
                numeric_supported=False,
                supported=False,
                reason="No citation marker such as [S1] was found in this sentence.",
            )

        if not valid:
            return ClaimVerification(
                sentence=sentence,
                claim=claim,
                citation_ids=tuple(citation_ids),
                valid_citations=(),
                invalid_citations=invalid,
                support_score=0.0,
                matched_terms=(),
                missing_terms=tuple(terms),
                missing_numbers=tuple(sorted(claim_numbers)),
                numeric_supported=False,
                supported=False,
                reason=(
                    "Citation ID(s) "
                    + ", ".join(f"[{cid}]" for cid in invalid)
                    + " do not exist in the retrieved sources."
                ),
            )

        # A sentence citing several valid sources is grounded in their union.
        # (The generator is instructed to cite only sources that support it.)
        evidence_text = "\n".join(
            f"{by_id[cid].section}\n{by_id[cid].text}" for cid in valid
        )
        evidence_terms = set(content_terms(evidence_text))
        matched = tuple(term for term in terms if term in evidence_terms)
        missing = tuple(term for term in terms if term not in evidence_terms)
        missing_numbers = tuple(sorted(claim_numbers - evidence_terms))
        numeric_supported = not missing_numbers
        support_score = len(matched) / len(terms) if terms else 0.0
        coverage_text = ", ".join(f"[{cid}]" for cid in valid)

        if invalid:
            return ClaimVerification(
                sentence=sentence,
                claim=claim,
                citation_ids=tuple(citation_ids),
                valid_citations=valid,
                invalid_citations=invalid,
                support_score=support_score,
                matched_terms=matched,
                missing_terms=missing,
                missing_numbers=missing_numbers,
                numeric_supported=numeric_supported,
                supported=False,
                reason=(
                    "Unknown citation ID(s) "
                    + ", ".join(f"[{cid}]" for cid in invalid)
                    + " were included."
                ),
            )

        if support_score < self.threshold:
            return ClaimVerification(
                sentence=sentence,
                claim=claim,
                citation_ids=tuple(citation_ids),
                valid_citations=valid,
                invalid_citations=(),
                support_score=support_score,
                matched_terms=matched,
                missing_terms=missing,
                missing_numbers=missing_numbers,
                numeric_supported=numeric_supported,
                supported=False,
                reason=(
                    f"Only {support_score:.0%} of claim terms appear in {coverage_text}; "
                    f"the minimum is {self.threshold:.0%}."
                ),
            )

        if not numeric_supported:
            return ClaimVerification(
                sentence=sentence,
                claim=claim,
                citation_ids=tuple(citation_ids),
                valid_citations=valid,
                invalid_citations=(),
                support_score=support_score,
                matched_terms=matched,
                missing_terms=missing,
                missing_numbers=missing_numbers,
                numeric_supported=False,
                supported=False,
                reason=(
                    "Number(s) "
                    + ", ".join(missing_numbers)
                    + f" do not appear in the cited passage {coverage_text}."
                ),
            )

        return ClaimVerification(
            sentence=sentence,
            claim=claim,
            citation_ids=tuple(citation_ids),
            valid_citations=valid,
            invalid_citations=(),
            support_score=support_score,
            matched_terms=matched,
            missing_terms=missing,
            missing_numbers=(),
            numeric_supported=True,
            supported=True,
            reason=(
                f"Grounded in {coverage_text}: {len(matched)}/{len(terms)} claim terms "
                "and all numbers found."
            ),
        )

    def _build_report(self, checks: tuple[ClaimVerification, ...]) -> VerificationReport:
        total = len(checks)
        supported = sum(1 for check in checks if check.supported)
        citation_coverage = (
            sum(1 for check in checks if check.citation_ids) / total if total else 0.0
        )

        if total == 0:
            status = STATUS_UNVERIFIED
            issues = (
                "No verifiable factual claims were found in the answer. "
                "Write cited sentences or abstain.",
            )
        elif supported == total:
            status = STATUS_VERIFIED
            issues = ()
        elif supported > 0:
            status = STATUS_PARTIAL
            issues = (
                f"{supported} of {total} claims passed verification; "
                f"{total - supported} need correction.",
            )
        else:
            status = STATUS_UNVERIFIED
            issues = (
                f"None of the {total} claims passed citation verification.",
            )

        return VerificationReport(
            status=status,
            passed=status == STATUS_VERIFIED,
            total_claims=total,
            supported_claims=supported,
            citation_coverage=citation_coverage,
            threshold=self.threshold,
            claims=checks,
            issues=issues,
        )
