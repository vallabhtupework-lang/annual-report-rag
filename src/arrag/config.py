"""Settings, read from environment variables (or a .env file loaded by the caller)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    # gemini (Google AI Studio key), vertex (Google Cloud project) or none (rule-based baseline only)
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini").lower())
    # Model names change often: check the Gemini / Vertex AI model list and override in .env.
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gemini-3.5-flash-lite"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "gemini-embedding-001"))
    # bm25 works offline with no key; hybrid adds Gemini/Vertex embeddings and fuses both rankings.
    retriever: str = field(default_factory=lambda: _env("RETRIEVER", "bm25").lower())
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "1200")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "8")))
    temperature: float = field(default_factory=lambda: float(_env("TEMPERATURE", "0")))
    gcp_project: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_PROJECT", ""))
    gcp_location: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_LOCATION", "us-central1"))
