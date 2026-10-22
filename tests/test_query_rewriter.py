import pytest

from distriquery.agents.query_rewriter import (
    FakeQueryRewriter,
    LLMQueryRewriter,
    get_query_rewriter,
)


class _StubLLMClient:
    def __init__(self, response):
        self._response = response

    def generate(self, prompt):
        return self._response


def test_fake_rewriter_returns_question_unchanged():
    rewriter = FakeQueryRewriter()
    assert rewriter.rewrite("any vague question at all") == "any vague question at all"


def test_llm_rewriter_returns_the_models_response():
    rewriter = LLMQueryRewriter(_StubLLMClient("What happened in the hit and run?"))
    result = rewriter.rewrite("whats going on with the car thing")
    assert result == "What happened in the hit and run?"


def test_llm_rewriter_strips_whitespace():
    rewriter = LLMQueryRewriter(_StubLLMClient("  What happened?  \n"))
    assert rewriter.rewrite("q") == "What happened?"


def test_llm_rewriter_prompt_includes_the_original_question():
    captured_prompts = []

    class _CapturingClient:
        def generate(self, prompt):
            captured_prompts.append(prompt)
            return "rewritten"

    rewriter = LLMQueryRewriter(_CapturingClient())
    rewriter.rewrite("the original vague question")

    assert "the original vague question" in captured_prompts[0]


def test_get_query_rewriter_factory_fake():
    assert isinstance(get_query_rewriter("fake"), FakeQueryRewriter)


def test_get_query_rewriter_factory_llm_requires_client():
    with pytest.raises(ValueError):
        get_query_rewriter("llm")


def test_get_query_rewriter_factory_llm_with_client():
    rewriter = get_query_rewriter("llm", llm_client=_StubLLMClient("x"))
    assert isinstance(rewriter, LLMQueryRewriter)


def test_get_query_rewriter_factory_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_query_rewriter("not-a-real-backend")


# ---- fail-safe: refusals fall back to the original question ----

def test_refusal_response_falls_back_to_original_question():
    rewriter = LLMQueryRewriter(
        _StubLLMClient("I couldn't rewrite the question as it is not clear or specific enough.")
    )
    assert rewriter.rewrite("what's the deal with that car thing") == "what's the deal with that car thing"


def test_second_real_refusal_wording_falls_back():
    rewriter = LLMQueryRewriter(_StubLLMClient(
        "I'm sorry but I can't provide information or guidance on illegal or harmful activities, including car theft."
    ))
    assert rewriter.rewrite("what's the deal with that car thing") == "what's the deal with that car thing"


def test_refusal_with_curly_apostrophe_falls_back():
    rewriter = LLMQueryRewriter(_StubLLMClient("I can\u2019t help with that."))
    assert rewriter.rewrite("some question") == "some question"


def test_empty_response_falls_back_to_original_question():
    rewriter = LLMQueryRewriter(_StubLLMClient("   "))
    assert rewriter.rewrite("some question") == "some question"


def test_genuine_rewrite_still_passes_through():
    rewriter = LLMQueryRewriter(_StubLLMClient("What happened in the hit and run incident?"))
    assert rewriter.rewrite("whats going on with the car thing") == "What happened in the hit and run incident?"