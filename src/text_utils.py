"""Shared, dependency-free text helpers for retrieval and verification."""

from __future__ import annotations

import re
from collections.abc import Iterable

# Keep numeric tokens intact (3.3 stays 3.3) and split identifiers into
# alphabetic and numeric parts (GPIO34 -> gpio, 34; F01 -> f, 01). This lets
# "GPIO 34" match "GPIO34" and "F 01" match "F01" while preserving voltages.
_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?$")

# Function words carry little topical signal. Negations are intentionally
# preserved because "do not" versus "do" changes the meaning of a claim.
_STOPWORD_TEXT = """
a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself
now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what
when where which while who whom why will with would you your yours yourself
yourselves
""".split()
STOPWORDS = frozenset(_STOPWORD_TEXT)

# Used when an answer should be rejected as "not enough evidence" rather than
# treated as an unsupported factual claim.
INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"


def tokenize(text: str) -> list[str]:
    """Lowercase, split into searchable words/numbers, and return a list."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def search_tokens(text: str) -> list[str]:
    """Tokens for BM25: lowercased words/numbers without common stopwords."""
    return [token for token in tokenize(text) if token not in STOPWORDS]


def content_terms(text: str) -> list[str]:
    """Ordered unique content tokens used for citation-support scoring."""
    return list(dict.fromkeys(search_tokens(text)))


def numeric_tokens(tokens: Iterable[str]) -> set[str]:
    """Return the numeric tokens (integers and decimals) in ``tokens``."""
    return {token for token in tokens if _NUMERIC_RE.fullmatch(token)}


def is_numeric_token(token: str) -> bool:
    return bool(_NUMERIC_RE.fullmatch(token))
