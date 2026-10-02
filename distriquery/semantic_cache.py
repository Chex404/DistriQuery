"""Semantic caching (literature review Section V — GPTCache pattern).

Caches a GENERATED ANSWER keyed by embedding similarity to a previous
question — if a near-duplicate question has been asked before for the
SAME tenant, the cached answer is returned immediately, skipping
retrieval, reranking, AND generation entirely. Given how slow real LLM
generation is in this project's own live tests (10-20+ seconds with a
real local Ollama model), this is a measurable win, not just a
theoretical one.

The invalidation problem (this cache is specifically built to be
testable against it — see experiments/stale_cache_after_reingestion.py):
your literature review's own research gap states that "neither GPTCache
nor subsequent embedding-based caching work addresses the invalidation
problem that arises in a continuously ingested, multi-tenant corpus —
when a new document version supersedes a cached answer's evidence, the
cached response may become incorrect." This cache closes that gap
directly: every entry is tagged with the tenant's corpus_version at
write time, and a cache lookup is rejected as stale — even for an
identical, high-similarity question — if the corpus has changed since.
"""

from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np

from distriquery.embedder import Embedder


@dataclass
class CacheEntry:
    question_vector: np.ndarray
    answer_payload: Any
    corpus_version: int


class SemanticCache:
    def __init__(self, embedder: Embedder, similarity_threshold: float = 0.95):
        self._embedder = embedder
        self._threshold = similarity_threshold
        self._entries: List[CacheEntry] = []

    def get(self, question: str, current_corpus_version: int) -> Optional[Any]:
        if not self._entries:
            return None

        query_vector = self._embedder.embed([question])[0]

        best_score, best_entry = -1.0, None
        for entry in self._entries:
            # Vectors are L2-normalized (established project convention —
            # same as HashingEmbedder/SentenceTransformerEmbedder), so a
            # plain dot product IS cosine similarity.
            score = float(np.dot(query_vector, entry.question_vector))
            if score > best_score:
                best_score, best_entry = score, entry

        if best_score < self._threshold:
            return None  # no sufficiently similar cached question

        if best_entry.corpus_version != current_corpus_version:
            return None  # STALE — the corpus has changed since this was cached

        return best_entry.answer_payload

    def put(self, question: str, answer_payload: Any, current_corpus_version: int) -> None:
        query_vector = self._embedder.embed([question])[0]
        self._entries.append(CacheEntry(query_vector, answer_payload, current_corpus_version))

    def __len__(self) -> int:
        return len(self._entries)