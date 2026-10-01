"""Generation-quality judging: faithfulness and answer relevance.

Completes the half of this project's primary research question that
retrieval metrics (Precision@K, Recall@K, MRR — see metrics.py) don't
touch at all: whether a GENERATED ANSWER is actually faithful to its
retrieved evidence, and whether it actually addresses the question asked.
These are the RAGAS-style metrics — reference-free, LLM-judged scores
rather than metrics computed against a fixed ground-truth answer.

This is a deliberately SIMPLIFIED, single-prompt approximation of RAGAS's
actual methodology, not a full re-implementation — real RAGAS decomposes
an answer into individual atomic claims and checks each one separately
against the context. Asking one prompt for one aggregate score is
cheaper and simpler to build and reason about, but less precise.

Same pluggable-backend pattern as everywhere else in this project:
- FakeJudge: deterministic, dependency-free, used in tests. NOT a real
  faithfulness/relevance judge — just significant-word overlap, same
  crude-but-honest approach as OverlapReranker.
- LLMJudge: the real thing, via any LLMClient. Written carefully, not
  exercised in this sandbox (no real LLM API access here) — first real
  test happens on your machine.
"""

import re
from abc import ABC, abstractmethod
from typing import List, Optional

from distriquery.generator import LLMClient
from distriquery.sparse_retrieval import tokenize


class Judge(ABC):
    @abstractmethod
    def score_faithfulness(self, answer: str, context_chunks: List[str]) -> float:
        """1.0 = every claim in the answer is supported by the given
        context; 0.0 = none of it is."""
        raise NotImplementedError

    @abstractmethod
    def score_answer_relevance(self, question: str, answer: str) -> float:
        """1.0 = the answer directly and fully addresses the question;
        0.0 = completely off-topic."""
        raise NotImplementedError


class FakeJudge(Judge):
    def score_faithfulness(self, answer: str, context_chunks: List[str]) -> float:
        answer_terms = set(tokenize(answer))
        if not answer_terms:
            return 1.0  # vacuously faithful — nothing claimed, nothing to contradict

        context_terms = set()
        for chunk_text in context_chunks:
            context_terms |= set(tokenize(chunk_text))

        supported = answer_terms & context_terms
        return len(supported) / len(answer_terms)

    def score_answer_relevance(self, question: str, answer: str) -> float:
        question_terms = set(tokenize(question))
        if not question_terms:
            return 0.0

        answer_terms = set(tokenize(answer))
        overlap = question_terms & answer_terms
        return len(overlap) / len(question_terms)


def _parse_score(response: str) -> float:
    # The leading "-?" matters: without it, "-0.3" silently matches at "0.3",
    # discarding the sign entirely and returning a POSITIVE 0.3 instead of a
    # negative (then-clamped-to-zero) value — a real bug caught by testing
    # this exact case, not a hypothetical one.
    match = re.search(r"(-?\d+\.?\d*)", response.strip())
    if not match:
        raise ValueError(f"Could not parse a numeric score from judge response: {response!r}")
    score = float(match.group(1))
    return max(0.0, min(1.0, score))  # clamp — a model can overshoot or return a negative


class LLMJudge(Judge):
    def __init__(self, llm_client: LLMClient):
        self._llm_client = llm_client

    def score_faithfulness(self, answer: str, context_chunks: List[str]) -> float:
        context = "\n\n".join(context_chunks)
        prompt = (
            "You are evaluating whether an AI-generated answer is faithful to "
            "(fully supported by) the given context.\n\n"
            f"Context:\n{context}\n\n"
            f"Answer:\n{answer}\n\n"
            "Does the answer contain any claims that are NOT supported by the "
            "context? Respond with ONLY a single number between 0.0 and 1.0, "
            "where 1.0 means the answer is completely faithful (every claim is "
            "supported by the context) and 0.0 means it is completely "
            "unsupported by the context. Respond with the number only, "
            "nothing else."
        )
        return _parse_score(self._llm_client.generate(prompt))

    def score_answer_relevance(self, question: str, answer: str) -> float:
        prompt = (
            "You are evaluating how relevant an AI-generated answer is to the "
            "question it was meant to address.\n\n"
            f"Question:\n{question}\n\n"
            f"Answer:\n{answer}\n\n"
            "Respond with ONLY a single number between 0.0 and 1.0, where 1.0 "
            "means the answer directly and fully addresses the question, and "
            "0.0 means it is completely off-topic. Respond with the number "
            "only, nothing else."
        )
        return _parse_score(self._llm_client.generate(prompt))


def get_judge(backend: str, llm_client: Optional[LLMClient] = None) -> Judge:
    if backend == "fake":
        return FakeJudge()
    if backend == "llm":
        if llm_client is None:
            raise ValueError("LLMJudge requires an llm_client")
        return LLMJudge(llm_client)
    raise ValueError(f"Unknown judge backend: {backend}")