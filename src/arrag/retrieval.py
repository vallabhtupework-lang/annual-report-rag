"""Retrieve the chunks of a report most likely to name subsidiaries, associates and JVs.

bm25   : keyword ranking, offline, no API key.
hybrid : BM25 + embedding similarity (Gemini or Vertex AI), fused with Reciprocal Rank Fusion.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import Settings

# Several phrasings, because reports describe group structure in different sections
# (Board's report, AOC-1, notes to consolidated financial statements).
SUBSIDIARY_QUERIES = [
    "list of subsidiaries wholly owned subsidiary step-down subsidiary",
    "Form AOC-1 statement containing salient features of financial statement of subsidiaries associate companies joint ventures",
    "associate companies and joint ventures share of profit percentage of holding",
    "group structure entities consolidated country of incorporation proportion of ownership interest",
    "companies which have become or ceased to be subsidiaries during the year",
]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, chunks: list[Document], settings: Settings | None = None, embeddings=None):
        self.chunks = chunks
        self.settings = settings or Settings()
        self.bm25 = BM25Okapi([_tokens(c.page_content) for c in chunks]) if chunks else None
        self.embeddings = embeddings
        self._vectors = None
        if self.settings.retriever == "hybrid" and chunks:
            self.embeddings = embeddings or _make_embeddings(self.settings)
            self._vectors = self.embeddings.embed_documents([c.page_content for c in chunks])

    def _bm25_rank(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(_tokens(query))
        return [i for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True) if scores[i] > 0]

    def _vector_rank(self, query: str) -> list[int]:
        q = self.embeddings.embed_query(query)
        sims = [_cosine(q, v) for v in self._vectors]
        return sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)

    def retrieve(self, queries: list[str] | None = None, top_k: int | None = None) -> list[Document]:
        if not self.chunks:
            return []
        queries = queries or SUBSIDIARY_QUERIES
        top_k = top_k or self.settings.top_k
        # Nothing to choose between. BM25 also scores zero or below on one or two chunks,
        # which used to leave short documents with no context at all.
        if len(self.chunks) <= top_k:
            return list(self.chunks)
        rankings = [self._bm25_rank(q) for q in queries]
        if self._vectors is not None:
            rankings += [self._vector_rank(q) for q in queries]
        order = _rrf(rankings)[:top_k]
        # Return in document order so the LLM reads pages in sequence.
        return [self.chunks[i] for i in sorted(order)]


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _make_embeddings(settings: Settings):
    if settings.llm_provider == "vertex":
        from langchain_google_vertexai import VertexAIEmbeddings

        return VertexAIEmbeddings(model_name=settings.embedding_model, project=settings.gcp_project or None,
                                  location=settings.gcp_location)
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
