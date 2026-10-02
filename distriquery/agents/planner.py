"""Query planner (Theory Primer, Part 3.4 — Routing).

Classifies each incoming query into a strategy BEFORE any expensive work
happens:
- "tool": a tool can answer this directly (arithmetic, today's date) —
  no retrieval needed at all.
- "multi_hop": the query has multiple parts or asks for a comparison,
  needing evidence chained across more than one retrieval step.
- "direct": everything else — the existing hybrid+rerank pipeline.

HeuristicQueryPlanner is fast, deterministic, and needs no LLM call for
routing itself — this is the default and what tests use.
"""

import re
from dataclasses import dataclass
from typing import Optional
from distriquery.generator import LLMClient

_ARITHMETIC_RE = re.compile(r"\d+(?:\.\d+)?\s*[\+\-\*/]\s*\d+(?:\.\d+)?")
_DATE_KEYWORDS = ("today's date", "current date", "what day is it", "what's today")
_MULTI_HOP_KEYWORDS = ("compare", "difference between", " vs ", " versus ", "both")


class PlanDecision:
    def __init__(self, strategy: str, tool_name: Optional[str] = None, tool_input: Optional[str] = None):
        self.strategy = strategy
        self.tool_name = tool_name
        self.tool_input = tool_input


class HeuristicQueryPlanner:
    def plan(self, query: str) -> PlanDecision:
        lowered = query.lower()

        if _ARITHMETIC_RE.search(query):
            return PlanDecision(strategy="tool", tool_name="calculator")
        if any(keyword in lowered for keyword in _DATE_KEYWORDS):
            return PlanDecision(strategy="tool", tool_name="current_date")
        if any(keyword in lowered for keyword in _MULTI_HOP_KEYWORDS):
            return PlanDecision(strategy="multi_hop")

        return PlanDecision(strategy="direct")

class LLMQueryPlanner:
    """Real LLM-based routing — see module docstring.

    tool_input (added after a real gap found via live testing): routing
    correctly identified "what is five plus seven" as arithmetic, but
    handing the raw question to CalculatorTool still failed — that tool's
    own regex has the IDENTICAL natural-language limitation the routing
    layer was just fixed for, just one step downstream. Fixed by having
    THIS SAME LLM call also extract a normalized expression ("5 + 7") as
    part of classification, and threading it through PlanDecision to the
    tool instead of the original question.
    """

    _VALID_CATEGORIES = {"tool_calculator", "tool_date", "multi_hop", "direct"}

    def __init__(self, llm_client: LLMClient):
        self._llm_client = llm_client

    def plan(self, query: str) -> PlanDecision:
        prompt = self._build_prompt(query)
        response = self._llm_client.generate(prompt).strip()
        category, extracted = self._parse_response(response)

        if category == "tool_calculator":
            return PlanDecision(strategy="tool", tool_name="calculator", tool_input=extracted)
        if category == "tool_date":
            return PlanDecision(strategy="tool", tool_name="current_date")
        if category == "multi_hop":
            return PlanDecision(strategy="multi_hop")
        return PlanDecision(strategy="direct")

    def _build_prompt(self, query: str) -> str:
        return (
            "Classify this question into EXACTLY ONE of these categories:\n"
            "- tool_calculator: a pure arithmetic calculation (e.g. '12 + 7', "
            "'what is five plus seven')\n"
            "- tool_date: asking for today's date or the current date\n"
            "- multi_hop: asking to compare, contrast, or find differences "
            "between two or more things\n"
            "- direct: any other factual question\n\n"
            "If the category is tool_calculator, respond EXACTLY in this "
            "format: tool_calculator: <expression using digits and symbols "
            "only, e.g. 5 + 7>\n"
            "Otherwise, respond with ONLY the category name.\n\n"
            f"Question: {query}"
        )

    def _parse_response(self, response: str):
        lowered = response.lower()
        for category in self._VALID_CATEGORIES:
            if category in lowered:
                if category == "tool_calculator" and ":" in response:
                    extracted = response.split(":", 1)[1].strip()
                    return category, extracted
                return category, None
        return "direct", None

def get_query_planner(backend: str, llm_client: Optional[LLMClient] = None):
    if backend == "heuristic":
        return HeuristicQueryPlanner()
    if backend == "llm":
        if llm_client is None:
            raise ValueError("LLMQueryPlanner requires an llm_client")
        return LLMQueryPlanner(llm_client)
    raise ValueError(f"Unknown query planner backend: {backend}")