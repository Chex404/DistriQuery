"""Generation.

Defines an LLMClient interface plus two implementations:

- FakeLLMClient: deterministic, no API key or network call. Builds an
  "answer" by extracting the most relevant sentence from the top retrieved
  chunk. Used in tests and this demo.

- AnthropicLLMClient: the real thing. Requires:
      pip install anthropic
      export ANTHROPIC_API_KEY=...
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from distriquery.vectorstore import SearchResult

PROMPT_TEMPLATE = """Answer the question using ONLY the context below. \
If the context doesn't contain the answer, say so — do not make anything up.

Context:
{context}

Question: {question}

Answer:"""


class LLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class FakeLLMClient(LLMClient):
    """Deterministic extractive stand-in — no network, no API key, no cost."""

    def generate(self, prompt: str) -> str:
        raise NotImplementedError(
            "FakeLLMClient.generate() is not used directly — "
            "see pipeline.py's use of extractive_answer()."
        )

    @staticmethod
    def extractive_answer(question: str, results: List[SearchResult]) -> str:
        if not results:
            return "I couldn't find anything relevant to answer that question."

        best = results[0].chunk.text.strip()
        first_sentence = best.split(". ")[0].strip()
        return f"{first_sentence}. (extracted from the top-ranked retrieved chunk)"


class AnthropicLLMClient(LLMClient):
    """Real LLM calls via the Anthropic API. Requires ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        import anthropic  # lazy import

        self._client = anthropic.Anthropic()
        self._model = model

    def generate(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

class OllamaLLMClient(LLMClient):
    """Real, free, local LLM calls via Ollama's local HTTP server. Requires
    Ollama installed and running (https://ollama.com), with the given
    model already pulled (e.g. `ollama pull llama3.2:3b`). No API key, no
    per-token cost — genuinely free and local, the same spirit as
    WhisperTranscriber and the real embedding/reranking models already
    running locally in this project.
    """

    def __init__(self, model: str = "llama3.2:3b", base_url: str = "http://localhost:11434"):
        self._model = model
        self._base_url = base_url.rstrip("/")

    def generate(self, prompt: str) -> str:
        import requests  # lazy import, same pattern as anthropic/whisper elsewhere

        response = requests.post(
            f"{self._base_url}/api/generate",
            json={"model": self._model, "prompt": prompt, "stream": False},
            timeout=120,  # local CPU inference can be slow, especially on longer prompts
        )
        response.raise_for_status()
        return response.json()["response"]


def build_prompt(question: str, results: List[SearchResult]) -> str:
    context = "\n\n".join(
        f"[chunk {r.chunk.position} from {r.chunk.source}]\n{r.chunk.text}" for r in results
    )
    return PROMPT_TEMPLATE.format(context=context, question=question)


def get_llm_client(backend: str, model: Optional[str] = None) -> LLMClient:
    """Each backend has its own sensible default model name — explicitly
    chosen per backend, not blindly shared. (A shared default caused a
    real bug in get_transcriber() earlier in this project: Pipeline
    always passed one backend's argument regardless of which was active,
    crashing the other backend. Applying that lesson here before it has
    a chance to recur.)
    """
    if backend == "fake":
        return FakeLLMClient()
    if backend == "anthropic":
        return AnthropicLLMClient(model=model if model is not None else "claude-sonnet-4-6")
    if backend == "ollama":
        return OllamaLLMClient(model=model if model is not None else "llama3.2:3b")
    raise ValueError(f"Unknown LLM backend: {backend}")