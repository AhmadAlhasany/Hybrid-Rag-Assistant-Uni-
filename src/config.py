"""Application configuration loaded from environment variables and ``.env``."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your-api-key",
    "replace_me",
    "changeme",
}


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc


def _path_env(name: str, default: Path) -> Path:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def normalise_api_key(raw: str | None) -> str | None:
    """Return a usable API key, treating empty values and placeholders as missing."""
    if raw is None:
        return None
    key = raw.strip()
    if key.lower() in _PLACEHOLDER_KEYS:
        return None
    return key


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Secrets are read only from the environment / ``.env``."""

    gemini_api_key: str | None = None
    gemini_model: str = DEFAULT_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL

    manuals_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "manuals")
    index_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "storage" / "index")

    top_k: int = 5
    candidate_k: int = 12
    chunk_size: int = 1000
    chunk_overlap: int = 160
    rrf_k: int = 60

    verification_threshold: float = 0.45
    max_repair_attempts: int = 1

    request_timeout_seconds: float = 45.0
    max_output_tokens: int = 2048
    temperature: float = 0.1

    def __post_init__(self) -> None:
        object.__setattr__(self, "gemini_api_key", normalise_api_key(self.gemini_api_key))
        object.__setattr__(self, "manuals_dir", Path(self.manuals_dir).expanduser().resolve())
        object.__setattr__(self, "index_dir", Path(self.index_dir).expanduser().resolve())

        if not self.gemini_model.strip():
            raise ValueError("GEMINI_MODEL must not be empty.")
        if not self.embedding_model.strip():
            raise ValueError("EMBEDDING_MODEL must not be empty.")
        if self.top_k < 1:
            raise ValueError("RAG_TOP_K must be at least 1.")
        if self.candidate_k < self.top_k:
            raise ValueError("RAG_CANDIDATE_K must be greater than or equal to RAG_TOP_K.")
        if self.chunk_size < 100:
            raise ValueError("RAG_CHUNK_SIZE must be at least 100 characters.")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be >= 0 and smaller than RAG_CHUNK_SIZE.")
        if self.rrf_k < 1:
            raise ValueError("RAG_RRF_K must be at least 1.")
        if not 0.0 <= self.verification_threshold <= 1.0:
            raise ValueError("VERIFICATION_THRESHOLD must be between 0 and 1.")
        if not 0 <= self.max_repair_attempts <= 3:
            raise ValueError("MAX_REPAIR_ATTEMPTS must be between 0 and 3.")
        if not 0 < self.request_timeout_seconds <= 300:
            raise ValueError("GEMINI_TIMEOUT_SECONDS must be greater than 0 and at most 300.")
        if not 64 <= self.max_output_tokens <= 8192:
            raise ValueError("GEMINI_MAX_OUTPUT_TOKENS must be between 64 and 8192.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("GEMINI_TEMPERATURE must be between 0 and 2.")

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Load ``.env`` (without overriding real env vars) and build settings."""
        dotenv_path = Path(env_file) if env_file is not None else PROJECT_ROOT / ".env"
        load_dotenv(dotenv_path=dotenv_path, override=False)

        raw_model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
        raw_embedding = os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL

        return cls(
            gemini_api_key=normalise_api_key(os.getenv("GEMINI_API_KEY")),
            gemini_model=raw_model,
            embedding_model=raw_embedding,
            manuals_dir=_path_env("MANUALS_DIR", PROJECT_ROOT / "data" / "manuals"),
            index_dir=_path_env("INDEX_DIR", PROJECT_ROOT / "storage" / "index"),
            top_k=_int_env("RAG_TOP_K", 5),
            candidate_k=_int_env("RAG_CANDIDATE_K", 12),
            chunk_size=_int_env("RAG_CHUNK_SIZE", 1000),
            chunk_overlap=_int_env("RAG_CHUNK_OVERLAP", 160),
            rrf_k=_int_env("RAG_RRF_K", 60),
            verification_threshold=_float_env("VERIFICATION_THRESHOLD", 0.45),
            max_repair_attempts=_int_env("MAX_REPAIR_ATTEMPTS", 1),
            request_timeout_seconds=_float_env("GEMINI_TIMEOUT_SECONDS", 45.0),
            max_output_tokens=_int_env("GEMINI_MAX_OUTPUT_TOKENS", 2048),
            temperature=_float_env("GEMINI_TEMPERATURE", 0.1),
        )

    def public_dict(self) -> dict[str, Any]:
        """Settings safe to display or serialize (never includes the API key)."""
        return {
            "gemini_model": self.gemini_model,
            "gemini_configured": self.gemini_configured,
            "embedding_model": self.embedding_model,
            "manuals_dir": str(self.manuals_dir),
            "index_dir": str(self.index_dir),
            "top_k": self.top_k,
            "candidate_k": self.candidate_k,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "rrf_k": self.rrf_k,
            "verification_threshold": self.verification_threshold,
            "max_repair_attempts": self.max_repair_attempts,
            "request_timeout_seconds": self.request_timeout_seconds,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Convenience wrapper used by the app and tests."""
    return Settings.from_env(env_file=env_file)
