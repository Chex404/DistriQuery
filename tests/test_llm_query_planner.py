import pytest


class _StubLLMClient:
    def __init__(self, response):
        self._response = response

    def generate(self, prompt):
        return self._response


def _planner(response):
    from distriquery.agents.planner import LLMQueryPlanner

    return LLMQueryPlanner(_StubLLMClient(response))


def test_tool_calculator_routes_to_calculator_tool():
    decision = _planner("tool_calculator").plan("what is five plus seven")
    assert decision.strategy == "tool"
    assert decision.tool_name == "calculator"


def test_tool_date_routes_to_current_date_tool():
    decision = _planner("tool_date").plan("what day is it")
    assert decision.strategy == "tool"
    assert decision.tool_name == "current_date"


def test_multi_hop_routes_correctly():
    decision = _planner("multi_hop").plan("how do these two things differ")
    assert decision.strategy == "multi_hop"
    assert decision.tool_name is None


def test_direct_routes_correctly():
    decision = _planner("direct").plan("what does the reranker do")
    assert decision.strategy == "direct"


def test_response_with_surrounding_whitespace_still_parses():
    decision = _planner("  tool_calculator  \n").plan("q")
    assert decision.strategy == "tool"
    assert decision.tool_name == "calculator"


def test_response_is_case_insensitive():
    decision = _planner("Tool_Calculator").plan("q")
    assert decision.tool_name == "calculator"


def test_response_with_extra_words_around_category_still_parses():
    decision = _planner("I believe the category is tool_date here").plan("q")
    assert decision.tool_name == "current_date"


def test_unparseable_response_falls_back_to_direct_safely():
    decision = _planner("I cannot determine a category for this").plan("q")
    assert decision.strategy == "direct"


def test_get_query_planner_factory_heuristic():
    from distriquery.agents.planner import HeuristicQueryPlanner, get_query_planner

    planner = get_query_planner("heuristic")
    assert isinstance(planner, HeuristicQueryPlanner)


def test_get_query_planner_factory_llm_requires_client():
    from distriquery.agents.planner import get_query_planner

    with pytest.raises(ValueError):
        get_query_planner("llm")  # no llm_client provided


def test_get_query_planner_factory_llm_with_client():
    from distriquery.agents.planner import LLMQueryPlanner, get_query_planner

    planner = get_query_planner("llm", llm_client=_StubLLMClient("direct"))
    assert isinstance(planner, LLMQueryPlanner)


def test_get_query_planner_factory_unknown_backend_raises():
    from distriquery.agents.planner import get_query_planner

    with pytest.raises(ValueError):
        get_query_planner("not-a-real-backend")

def test_tool_calculator_extracts_normalized_expression():
    decision = _planner("tool_calculator: 5 + 7").plan("what is five plus seven")
    assert decision.strategy == "tool"
    assert decision.tool_name == "calculator"
    assert decision.tool_input == "5 + 7"


def test_tool_calculator_extraction_handles_whitespace_and_case():
    decision = _planner("  Tool_Calculator:   5+7  ").plan("q")
    assert decision.tool_input == "5+7"


def test_non_calculator_categories_have_no_tool_input():
    decision = _planner("direct").plan("q")
    assert decision.tool_input is None