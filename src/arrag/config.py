"""Settings, read from environment variables (or a .env file loaded by the caller)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    # A blank line such as "TOP_K=" in .env should mean "use the default", not an empty value.
    return os.environ.get(name, "").strip() or default


def _int_env(name: str, default: str) -> int:
    value = _env(name, default)
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {value!r}. Check your .env file.") from None


@dataclass
class Settings:
    # gemini (Google AI Studio key), vertex (Google Cloud project) or none (rule-based baseline only)
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini").lower())
    # Model names change often: check the Gemini / Vertex AI model list and override in .env.
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gemini-3.5-flash-lite"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "gemini-embedding-001"))
    # bm25 works offline with no key; hybrid adds Gemini/Vertex embeddings and fuses both rankings.
    retriever: str = field(default_factory=lambda: _env("RETRIEVER", "bm25").lower())
    chunk_size: int = field(default_factory=lambda: _int_env("CHUNK_SIZE", "1200"))
    chunk_overlap: int = field(default_factory=lambda: _int_env("CHUNK_OVERLAP", "150"))
    top_k: int = field(default_factory=lambda: _int_env("TOP_K", "8"))
    # Read every page of the group company list, in batches, instead of only the top search results.
    full_lists: bool = field(default_factory=lambda: _env("FULL_LISTS", "true").lower() not in ("false", "0", "no"))
    batch_chars: int = field(default_factory=lambda: _int_env("BATCH_CHARS", "5000"))
    temperature: float = field(default_factory=lambda: float(_env("TEMPERATURE", "0")))
    gcp_project: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_PROJECT", ""))
    gcp_location: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_LOCATION", "us-central1"))

    def __post_init__(self):
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1, otherwise the model receives no text.")
        if self.batch_chars < 1:
            raise ValueError("BATCH_CHARS must be at least 1.")
        if self.chunk_size < 1 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_SIZE must be positive and CHUNK_OVERLAP smaller than CHUNK_SIZE.")


def gemini_api_key() -> str:
    """The first usable key from the environment, or "". The .env.example placeholder does not count."""
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        value = os.environ.get(name, "").strip().strip("\"'")
        if value and value != "your-ai-studio-key":
            return value
    return ""


def rag_configured(settings: Settings) -> bool:
    """Whether RAG has credentials to try. It does not check that they are accepted."""
    if settings.llm_provider == "gemini":
        return bool(gemini_api_key())
    if settings.llm_provider == "vertex":
        return bool(settings.gcp_project or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip())
    return False
