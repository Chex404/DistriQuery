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
    options: Any = None


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        similarity_threshold: float = 0.95,
        max_entries: int = 256,
    ):
        self._embedder = embedder
        self._threshold = similarity_threshold
        self._max_entries = max_entries
        self._entries: List[CacheEntry] = []

    def get(self, question: str, current_corpus_version: int, options: Any = None) -> Optional[Any]:
        if not self._entries:
            return None

        query_vector = self._embedder.embed([question])[0]

        best_score, best_entry = -1.0, None
        for entry in self._entries:
            # Stale entries (older corpus state) and entries computed under
            # different request options can never be served, so they must not
            # be allowed to shadow a valid entry either.
            if entry.corpus_version != current_corpus_version:
                continue
            if entry.options != options:
                continue
            # Vectors are L2-normalized (project convention), so a plain
            # dot product IS cosine similarity.
            score = float(np.dot(query_vector, entry.question_vector))
            if score > best_score:
                best_score, best_entry = score, entry

        if best_entry is None or best_score < self._threshold:
            return None

        return best_entry.answer_payload

    def put(
        self,
        question: str,
        answer_payload: Any,
        current_corpus_version: int,
        options: Any = None,
    ) -> None:
        query_vector = self._embedder.embed([question])[0]
        # Drop entries from other corpus states: they can never be served again.
        self._entries = [e for e in self._entries if e.corpus_version == current_corpus_version]
        self._entries.append(CacheEntry(query_vector, answer_payload, current_corpus_version, options))
        # Bound memory: evict oldest first.
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries:]

    def __len__(self) -> int:
        return len(self._entries)
