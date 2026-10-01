"""Runs faithfulness + answer-relevance evaluation against the golden
dataset, for real — completing the generation-quality half of the
primary research question that run_evaluation.py's retrieval-only
comparison doesn't touch.

Usage:
    python scripts/run_generation_evaluation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distriquery.config import Settings  # noqa: E402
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
        llm_backend="fake",
        vector_store_backend="in-memory",
        reranker_backend="overlap",
        agent_enabled=False,
        judge_backend="fake",
    )

    pipeline = Pipeline(settings=settings)
    chunk_count = pipeline.ingest_document(SAMPLE_TXT_SOURCE)
    print(f"Ingested {SAMPLE_TXT_SOURCE} -> {chunk_count} chunks")
    print(f"Golden set: {len(SAMPLE_TXT_GOLDEN_SET)} queries")
    print(f"Judge backend: {settings.judge_backend}\n")

    judge = get_judge(settings.judge_backend)
    summary = evaluate_generation(pipeline, SAMPLE_TXT_GOLDEN_SET, judge, strategy_name="hybrid+reranked")

    print(f"Mean faithfulness:      {summary.mean_faithfulness:.3f}")
    print(f"Mean answer relevance:  {summary.mean_answer_relevance:.3f}\n")

    for r in summary.results:
        print(f"  Q: {r.query}")
        print(f"     faithfulness={r.faithfulness:.3f}  relevance={r.answer_relevance:.3f}")

    print(
        "\nNote: this is the FAKE judge (word-overlap proxy, no real LLM call) "
        "— set JUDGE_BACKEND=llm in .env, with a real llm_client passed to "
        "get_judge(), for genuine LLM-as-judge scoring."
    )


if __name__ == "__main__":
    main()