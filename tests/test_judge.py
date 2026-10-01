import pytest

from distriquery.evaluation.judge import FakeJudge, LLMJudge, _parse_score, get_judge


# ---- FakeJudge.score_faithfulness ----

def test_faithfulness_high_when_answer_fully_supported_by_context():
    judge = FakeJudge()

    score = judge.score_faithfulness(
        answer="Kafka partitions events across distributed brokers",
        context_chunks=["Kafka partitions events across a distributed cluster of brokers."],
    )

    assert score == 1.0


def test_faithfulness_lower_when_answer_contains_unsupported_claims():
    judge = FakeJudge()

    score = judge.score_faithfulness(
        answer="Kafka was invented by aliens in the year 3000",
        context_chunks=["Kafka partitions events across a distributed cluster of brokers."],
    )

    assert 0.0 < score < 1.0  # "kafka" is supported, most other words aren't


def test_faithfulness_zero_when_answer_shares_nothing_with_context():
    judge = FakeJudge()

    score = judge.score_faithfulness(
        answer="completely unrelated statement about cooking recipes",
        context_chunks=["Kafka partitions events across a distributed cluster of brokers."],
    )

    assert score == 0.0


def test_faithfulness_empty_answer_is_vacuously_faithful():
    judge = FakeJudge()

    score = judge.score_faithfulness(answer="", context_chunks=["some context"])

    assert score == 1.0


def test_faithfulness_combines_multiple_context_chunks():
    """"handles" is a real word in the answer that appears in neither
    context chunk — correctly NOT counted as supported, since this is a
    literal word-overlap proxy with no synonym/paraphrase understanding
    (same honest limitation as OverlapReranker)."""
    judge = FakeJudge()

    score = judge.score_faithfulness(
        answer="Kafka handles partitioning",
        context_chunks=["Kafka is a streaming platform.", "Partitioning splits data across nodes."],
    )

    assert score == pytest.approx(2 / 3)  # "kafka" + "partitioning" supported, "handles" is not


# ---- FakeJudge.score_answer_relevance ----

def test_relevance_high_when_answer_echoes_question_terms():
    """Exactly 0.5, not higher — "decide" (question) vs "decides" (answer)
    don't match under literal tokenization with no stemming. This is a
    real, honest limitation worth knowing: this proxy undercounts
    relevance whenever the answer paraphrases the question's wording
    rather than repeating it verbatim.
    """
    judge = FakeJudge()

    score = judge.score_answer_relevance(
        question="What does the query planner decide?",
        answer="The query planner decides between direct and multi-hop retrieval.",
    )

    assert score == 0.5


def test_relevance_zero_when_answer_shares_nothing_with_question():
    judge = FakeJudge()

    score = judge.score_answer_relevance(
        question="What does the query planner decide?",
        answer="Completely unrelated statement about cooking recipes.",
    )

    assert score == 0.0


def test_relevance_empty_question_returns_zero():
    judge = FakeJudge()

    assert judge.score_answer_relevance(question="", answer="anything") == 0.0


# ---- _parse_score ----

def test_parse_score_clean_number():
    assert _parse_score("0.8") == 0.8


def test_parse_score_number_embedded_in_text():
    assert _parse_score("The faithfulness score is 0.75 based on my analysis.") == 0.75


def test_parse_score_clamps_values_above_one():
    assert _parse_score("1.5") == 1.0


def test_parse_score_clamps_negative_values():
    assert _parse_score("-0.3") == 0.0


def test_parse_score_raises_when_nothing_parseable():
    with pytest.raises(ValueError):
        _parse_score("I cannot determine a score for this.")


# ---- get_judge factory ----

def test_get_judge_factory_fake():
    judge = get_judge("fake")
    assert isinstance(judge, FakeJudge)


def test_get_judge_factory_llm_requires_client():
    with pytest.raises(ValueError):
        get_judge("llm")  # no llm_client provided


def test_get_judge_factory_llm_with_client():
    class _StubClient:
        def generate(self, prompt):
            return "0.9"

    judge = get_judge("llm", llm_client=_StubClient())
    assert isinstance(judge, LLMJudge)


def test_get_judge_factory_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_judge("not-a-real-backend")


# ---- LLMJudge, using a stub client (proves the prompt/parse plumbing
# works correctly without needing a real LLM) ----

def test_llm_judge_faithfulness_uses_stub_client_and_parses_response():
    class _StubClient:
        def generate(self, prompt):
            assert "faithful" in prompt.lower()
            return "0.65"

    judge = LLMJudge(_StubClient())
    score = judge.score_faithfulness("some answer", ["some context"])

    assert score == 0.65


def test_llm_judge_relevance_uses_stub_client_and_parses_response():
    class _StubClient:
        def generate(self, prompt):
            assert "relevant" in prompt.lower()
            return "0.42"

    judge = LLMJudge(_StubClient())
    score = judge.score_answer_relevance("some question", "some answer")

    assert score == 0.42