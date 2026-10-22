"""Single source of truth for isolated, test-safe Settings objects.

Used by both tests/ (via the test suite) and distriquery/experiments/
harness.py (via experiment_settings()) — living in the main package
rather than under tests/ specifically so neither has to reach into the
other's territory to import this.

Every test/experiment file that builds its own Settings() object
directly (rather than relying on conftest.py's autouse fixture, which
only patches the GLOBAL settings singleton) should use this instead of
maintaining its own separate copy. This exists because the alternative —
each file keeping an independently written "every backend field set to a
safe value" list — has already caused the exact same bug THREE separate
times: a new backend setting gets added to the real Settings class, and
every helper that doesn't ALSO get updated silently falls through to
that setting's class-level default, which reads the developer's real
.env at import time. One shared function means a new setting needs
updating in exactly ONE place, not N (and counting).
"""

from distriquery.config import Settings


def test_settings(**overrides) -> Settings:
    """Returns a fully-isolated, test-safe Settings object. Pass any
    keyword argument to override a specific field (e.g.
    test_settings(chunk_size=80)) — everything else still comes from the
    safe defaults below.
    """
    defaults = dict(
        chunk_size=300,
        chunk_overlap=30,
        top_k=3,
        embedding_backend="hashing",
        embedding_dim=128,
        llm_backend="fake",
        vector_store_backend="in-memory",
        reranker_backend="overlap",
        reranker_min_score=None,
        agent_enabled=False,
        query_planner_backend="heuristic",
        transcriber_backend="fake",
        video_chunk_duration=45.0,
        judge_backend="fake",
        ocr_enabled=False,
        ocr_backend="fake",
        query_rewriting_enabled=False,
        query_rewriter_backend="fake",
        semantic_cache_enabled=False,
        clip_backend="fake",
        clip_min_score=None,
    )
    defaults.update(overrides)
    return Settings(**defaults)