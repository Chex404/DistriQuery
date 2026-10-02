"""Runs faithfulness + answer-relevance evaluation against the golden
dataset. LLM_BACKEND and JUDGE_BACKEND are read from your real .env, so
set LLM_BACKEND=ollama and JUDGE_BACKEND=llm there to get genuine
LLM-as-judge scoring instead of the word-overlap FakeJudge proxy.
Retrieval-related settings (embedding, vector store, reranker) stay
fixed to fast, isolated test backends regardless — this script evaluates
GENERATION and JUDGING quality, not retrieval quality (see
run_evaluation.py for that).

Usage:
    python scripts/run_generation_evaluation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distriquery.config import Settings
from distriquery.config import settings as env_settings  # noqa: E402
from distriquery.evaluation.generation_runner import evaluate_generation  # noqa: E402
from distriquery.evaluation.golden_dataset import SAMPLE_TXT_GOLDEN_SET, SAMPLE_TXT_SOURCE  # noqa: E402
from distriquery.evaluation.judge import get_judge  # noqa: E402
from distriquery.pipeline import Pipeline  # noqa: E402


def main():
    settings = Settings(
        chunk_size=500,
        chunk_overlap=50,
        top_k=4,
        embedding_backend="hashing",
        embedding_dim=128,
        llm_backend=env_settings.llm_backend,  # real .env choice, e.g. "ollama"
        vector_store_backend="in-memory",
        reranker_backend="overlap",
        agent_enabled=False,
        judge_backend=env_settings.judge_backend,  # real .env choice, e.g. "llm"
    )

    pipeline = Pipeline(settings=settings)
    chunk_count = pipeline.ingest_document(SAMPLE_TXT_SOURCE)
    print(f"Ingested {SAMPLE_TXT_SOURCE} -> {chunk_count} chunks")
    print(f"Golden set: {len(SAMPLE_TXT_GOLDEN_SET)} queries")
    print(f"LLM backend (generation): {settings.llm_backend}")
    print(f"Judge backend: {settings.judge_backend}\n")

    if settings.judge_backend == "llm":
        # Deliberately a SEPARATE, larger model than the generator, so
        # this isolates "does a more capable judge score more sensibly" -
        # using the same llm_client for both would confound that question
        # with "did a different model also change the answers themselves".
        from distriquery.generator import OllamaLLMClient

        judge_llm_client = OllamaLLMClient(model="llama3.1:8b")
        judge = get_judge("llm", llm_client=judge_llm_client)
    else:
        judge = get_judge("fake")

    summary = evaluate_generation(pipeline, SAMPLE_TXT_GOLDEN_SET, judge, strategy_name="hybrid+reranked")

    print(f"Mean faithfulness:      {summary.mean_faithfulness:.3f}")
    print(f"Mean answer relevance:  {summary.mean_answer_relevance:.3f}\n")

    for r in summary.results:
        print(f"  Q: {r.query}")
        print(f"     A: {r.answer}")
        print(f"     faithfulness={r.faithfulness:.3f}  relevance={r.answer_relevance:.3f}")


if __name__ == "__main__":
    main()