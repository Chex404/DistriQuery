"""Query rewriting - improves WHAT GETS SEARCHED FOR, before retrieval
happens. Different from the query PLANNER (agents/planner.py), which
decides HOW to answer (tool, multi_hop, direct).

Pipeline integration: the REWRITTEN query is used for retrieval and
reranking, but the ORIGINAL question is what the generator sees.
"""

from abc import ABC, abstractmethod
from typing import Optional

from distriquery.generator import LLMClient


class QueryRewriter(ABC):
    @abstractmethod
    def rewrite(self, question: str) -> str:
        raise NotImplementedError


class FakeQueryRewriter(QueryRewriter):
    def rewrite(self, question: str) -> str:
        return question


class LLMQueryRewriter(QueryRewriter):
    """Real LLM rewriting, with a fail-safe.

    Found via live testing with a small local model: on vague questions it
    sometimes refuses ("I couldn't rewrite...", "I'm sorry but I can't...")
    instead of rewriting, and that refusal text then became the literal
    search query. When the response looks like a refusal (or is empty),
    fall back to the ORIGINAL question. A keyword list cannot catch every
    refusal wording or any meaning-drift; a false positive just falls back
    to the original question, which is harmless.
    """

    _REFUSAL_PATTERNS = (
        "i couldn't", "i can't", "i cannot", "i'm not able", "i am not able",
        "i'm unable", "i am unable", "i won't", "sorry", "as an ai",
    )

    def __init__(self, llm_client: LLMClient):
        self._llm_client = llm_client

    def rewrite(self, question: str) -> str:
        prompt = (
            "Rewrite the following question so a search system can match it "
            "to documents. Only fix wording: spell out vague references and "
            "abbreviations, and fix grammar. Do NOT add any new details, "
            "times, places, topics or assumptions that are not already in "
            "the question. If the question is already clear, return it "
            "EXACTLY as written. Respond with ONLY the question, nothing "
            "else.\n\n"
            f"Question: {question}"
        )
        response = self._llm_client.generate(prompt).strip()
        normalized = response.lower().replace("\u2019", "'")

        if not response or any(p in normalized for p in self._REFUSAL_PATTERNS):
            return question

        return response


def get_query_rewriter(backend: str, llm_client: Optional[LLMClient] = None) -> QueryRewriter:
    if backend == "fake":
        return FakeQueryRewriter()
    if backend == "llm":
        if llm_client is None:
            raise ValueError("LLMQueryRewriter requires an llm_client")
        return LLMQueryRewriter(llm_client)
    raise ValueError(f"Unknown query rewriter backend: {backend}")