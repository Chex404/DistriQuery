"""Generation-quality evaluation runner.

Complements runner.py's evaluate_retrieval() — that scores RETRIEVAL
only, with no LLM involved at all. This scores the GENERATED ANSWER via
a Judge, actually running the full pipeline end to end.
"""

from dataclasses import dataclass
from typing import List

from distriquery.evaluation.golden_dataset import GoldenExample
from distriquery.evaluation.judge import Judge


@dataclass
class GenerationEvaluationResult:
    query: str
    answer: str
    faithfulness: float
    answer_relevance: float


@dataclass
class GenerationEvaluationSummary:
    strategy_name: str
    results: List[GenerationEvaluationResult]
    mean_faithfulness: float
    mean_answer_relevance: float


def evaluate_generation(
    pipeline,
    golden_set: List[GoldenExample],
    judge: Judge,
    strategy_name: str = "unnamed",
    **answer_kwargs,
) -> GenerationEvaluationSummary:
    results: List[GenerationEvaluationResult] = []

    for example in golden_set:
        payload = pipeline.answer(example.query, **answer_kwargs)
        context_chunks = [c.snippet for c in payload.citations]

        faithfulness = judge.score_faithfulness(payload.answer, context_chunks)
        relevance = judge.score_answer_relevance(example.query, payload.answer)

        results.append(
            GenerationEvaluationResult(
                query=example.query,
                answer=payload.answer,
                faithfulness=faithfulness,
                answer_relevance=relevance,
            )
        )

    n = len(results) or 1
    return GenerationEvaluationSummary(
        strategy_name=strategy_name,
        results=results,
        mean_faithfulness=sum(r.faithfulness for r in results) / n,
        mean_answer_relevance=sum(r.answer_relevance for r in results) / n,
    )