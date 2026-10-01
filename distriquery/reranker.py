"""Reranking.

Two-stage retrieval pattern (Theory Primer, Part 1.6): hybrid retrieval
(Part 1.5) is optimized for speed over the whole corpus and returns a
broader shortlist; a reranker then re-scores just that shortlist with a
more expensive-but-more-accurate model, and only the final top-k survive
to reach the LLM.

min_score (added after real end-to-end testing surfaced a real gap):
without a floor, both rerankers always return exactly top_k results as
long as the corpus has that many chunks — padding with whatever scores
"least badly" among the leftovers, even if nothing left actually matches
the query. This matters more than it looks: FakeLLMClient only extracts
from the #1 result, so padding was invisible in testing, but
build_prompt() stuffs every retrieved chunk into the real LLM's context —
meaning irrelevant padding would genuinely reach a real model's prompt,
not just sit cosmetically in the citations list. Each reranker's min_score
lives on ITS OWN scale (term-overlap count vs. cross-encoder logit), so
it's a per-instance constructor argument, not one shared value — these
two scores are not comparable to each other.

apply_floor (added after a second real gap: combining source_filter with
a vague, task-style query like "summarize this" returned zero citations,
because the floor independently re-judged the one candidate
source_filter had already explicitly selected, and excluded it for
sharing no literal words with the query). When a caller explicitly scopes
retrieval to one source, that scoping choice IS the relevance signal —
the floor should only protect against padding when searching the WHOLE
corpus with no explicit scope. Pipeline passes apply_floor=(source_filter
is None), so the floor's default behavior for ordinary open-corpus
queries is completely unchanged.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from distriquery.sparse_retrieval import tokenize
from distriquery.vectorstore import SearchResult

# A minimal, standard English stopword list. Without this, min_score=1 is
# easy to satisfy by accident — e.g. a query and a chunk sharing only the
# word "what" or "and" would count as "1 overlapping term" and pass the
# floor, even though that overlap carries no actual relevance signal.
# Found via a real end-to-end test: a genuinely irrelevant chunk cleared
# min_score=1 purely because it happened to also contain the word "what".
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "is", "are", "was", "were",
        "be", "been", "being", "to", "of", "in", "on", "at", "by", "for",
        "with", "about", "as", "from", "this", "that", "these", "those", "it",
        "its", "what", "which", "who", "whom", "i", "you", "he", "she", "we",
        "they", "do", "does", "did", "have", "has", "had", "will", "would",
        "can", "could", "should", "not", "no", "so", "than", "then", "there",
        "here", "when", "where", "how", "all", "both", "each", "more", "most",
        "some", "such", "only", "own", "same", "just", "now",
    }
)


def _significant_terms(text: str) -> set:
    """Tokenize and drop stopwords — what's left is what actually carries
    relevance signal for overlap scoring.
    """
    return set(tokenize(text)) - _STOPWORDS


class Reranker(ABC):
    @abstractmethod
    def rerank(
        self, query: str, results: List[SearchResult], top_k: int, apply_floor: bool = True
    ) -> List[SearchResult]:
        raise NotImplementedError


class OverlapReranker(Reranker):
    """Scores each candidate by how many distinct, non-stopword query terms
    appear in its text. Crude compared to a real cross-encoder — it can't
    judge meaning, just raw word overlap — but deterministic, free, and
    exercises the real two-stage interface end to end.

    min_score defaults to 1: a chunk sharing ZERO significant query terms
    has no lexical relevance signal at all under this scoring method, so
    it's excluded rather than padded in just to fill top_k.
    """

    def __init__(self, min_score: float = 1.0):
        self._min_score = min_score

    def rerank(
        self, query: str, results: List[SearchResult], top_k: int, apply_floor: bool = True
    ) -> List[SearchResult]:
        if not results:
            return []

        query_terms = _significant_terms(query)

        def overlap_score(result: SearchResult) -> int:
            chunk_terms = _significant_terms(result.chunk.text)
            return len(query_terms & chunk_terms)

        effective_min_score = self._min_score if apply_floor else 0
        filtered = [r for r in results if overlap_score(r) >= effective_min_score]
        reranked = sorted(filtered, key=overlap_score, reverse=True)
        return reranked[:top_k]


class CrossEncoderReranker(Reranker):
    """Real cross-encoder reranking via sentence-transformers' CrossEncoder.

    min_score defaults to 0.0 — ms-marco-MiniLM-L-6-v2 (the default model)
    outputs a raw logit where positive scores generally indicate the pair
    is more relevant than not, relative to its training distribution. This
    default is a reasonable starting point, not a precisely-tuned value —
    worth revisiting against real query/document pairs from this project's
    own corpus if false exclusions show up in practice.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", min_score: float = 0.0):
        from sentence_transformers import CrossEncoder  # lazy import

        self._model = CrossEncoder(model_name)
        self._min_score = min_score

    def rerank(
        self, query: str, results: List[SearchResult], top_k: int, apply_floor: bool = True
    ) -> List[SearchResult]:
        if not results:
            return []

        pairs = [(query, r.chunk.text) for r in results]
        scores = self._model.predict(pairs)

        effective_min_score = self._min_score if apply_floor else float("-inf")
        scored = [(r, s) for r, s in zip(results, scores) if s >= effective_min_score]
        scored.sort(key=lambda pair: -pair[1])
        return [SearchResult(chunk=r.chunk, score=float(s)) for r, s in scored[:top_k]]


def get_reranker(
    backend: str,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    min_score: Optional[float] = None,
) -> Reranker:
    if backend == "overlap":
        return OverlapReranker(min_score=min_score if min_score is not None else 1.0)
    if backend == "cross-encoder":
        return CrossEncoderReranker(
            model_name=model_name, min_score=min_score if min_score is not None else 0.0
        )
    raise ValueError(f"Unknown reranker backend: {backend}")