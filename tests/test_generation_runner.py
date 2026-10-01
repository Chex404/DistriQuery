from dataclasses import dataclass
from typing import List

from distriquery.evaluation.generation_runner import evaluate_generation
from distriquery.evaluation.golden_dataset import GoldenExample
from distriquery.evaluation.judge import FakeJudge


@dataclass
class _FakeCitation:
    snippet: str


@dataclass
class _FakePayload:
    answer: str
    citations: List[_FakeCitation]


class _FakePipeline:
    """Stand-in for Pipeline — avoids needing the real embedder/vector
    store/reranker/generator stack just to test this runner's own logic
    (aggregation, judge wiring), which is independent of how any
    particular answer was produced.
    """

    def __init__(self, answers_by_query):
        self._answers_by_query = answers_by_query
        self.received_kwargs = None

    def answer(self, query, **kwargs):
        self.received_kwargs = kwargs
        return self._answers_by_query[query]


def test_evaluate_generation_scores_a_faithful_relevant_answer_highly():
    golden_set = [GoldenExample(query="What is Kafka?", relevant_positions={0})]
    pipeline = _FakePipeline(
        {
            "What is Kafka?": _FakePayload(
                answer="Kafka is a distributed streaming platform",
                citations=[_FakeCitation(snippet="Kafka is a distributed event streaming platform.")],
            )
        }
    )

    summary = evaluate_generation(pipeline, golden_set, FakeJudge(), strategy_name="test")

    assert summary.strategy_name == "test"
    assert summary.mean_faithfulness == 1.0
    assert len(summary.results) == 1


def test_evaluate_generation_scores_an_unfaithful_irrelevant_answer_lowly():
    golden_set = [GoldenExample(query="What is the weather?", relevant_positions={0})]
    pipeline = _FakePipeline(
        {
            "What is the weather?": _FakePayload(
                answer="Dinosaurs went extinct 66 million years ago",
                citations=[_FakeCitation(snippet="Rain and storm chances go up this weekend.")],
            )
        }
    )

    summary = evaluate_generation(pipeline, golden_set, FakeJudge(), strategy_name="test")

    assert summary.mean_faithfulness == 0.0
    assert summary.mean_answer_relevance == 0.0


def test_evaluate_generation_averages_across_multiple_queries():
    golden_set = [
        GoldenExample(query="good one", relevant_positions={0}),
        GoldenExample(query="bad one", relevant_positions={0}),
    ]
    pipeline = _FakePipeline(
        {
            "good one": _FakePayload(
                answer="exact match words", citations=[_FakeCitation(snippet="exact match words here")]
            ),
            "bad one": _FakePayload(answer="zzz nonmatching qqq", citations=[_FakeCitation(snippet="different text")]),
        }
    )

    summary = evaluate_generation(pipeline, golden_set, FakeJudge(), strategy_name="test")

    assert len(summary.results) == 2
    # mean should sit strictly between the two individual extremes
    assert 0.0 < summary.mean_faithfulness < 1.0


def test_evaluate_generation_passes_extra_kwargs_through_to_pipeline_answer():
    """Confirms rerank=/use_agent=/source_filter= etc. reach pipeline.answer()
    unchanged, so this runner can evaluate the SAME configurations
    Section 5.2's retrieval-only comparison already covers.
    """
    golden_set = [GoldenExample(query="q", relevant_positions={0})]
    pipeline = _FakePipeline(
        {"q": _FakePayload(answer="a", citations=[_FakeCitation(snippet="a")])}
    )

    evaluate_generation(pipeline, golden_set, FakeJudge(), use_agent=True, source_filter="myfile.mp4")

    assert pipeline.received_kwargs == {"use_agent": True, "source_filter": "myfile.mp4"}


def test_evaluate_generation_on_empty_golden_set_does_not_crash():
    pipeline = _FakePipeline({})

    summary = evaluate_generation(pipeline, [], FakeJudge())

    assert summary.results == []
    assert summary.mean_faithfulness == 0.0
    assert summary.mean_answer_relevance == 0.0