import pytest

from distriquery.chunker import Chunk
from distriquery.reranker import OverlapReranker, get_reranker
from distriquery.vectorstore import SearchResult


def _make_result(chunk_id, text, score=0.5):
    chunk = Chunk(chunk_id=chunk_id, text=text, source="doc1", position=0)
    return SearchResult(chunk=chunk, score=score)


def test_overlap_reranker_promotes_higher_term_overlap():
    results = [
        _make_result("a", "completely unrelated content about cooking"),
        _make_result("b", "Kafka partitions events across distributed brokers"),
    ]
    reranker = OverlapReranker()

    reranked = reranker.rerank("kafka distributed partitions", results, top_k=2)

    assert reranked[0].chunk.chunk_id == "b"


def test_overlap_reranker_respects_top_k():
    results = [_make_result(str(i), f"apple banana cherry {i}") for i in range(10)]
    reranker = OverlapReranker()

    reranked = reranker.rerank("apple banana", results, top_k=3)

    assert len(reranked) == 3


def test_overlap_reranker_on_empty_results_returns_empty():
    reranker = OverlapReranker()
    assert reranker.rerank("anything", [], top_k=4) == []


def test_get_reranker_factory_overlap():
    reranker = get_reranker("overlap")
    assert isinstance(reranker, OverlapReranker)


def test_get_reranker_factory_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_reranker("not-a-real-backend")


# ---- min_score / relevance-floor tests ----
# Regression coverage for a real gap found via live end-to-end testing:
# without a floor, the reranker always padded out to top_k even when
# nothing left actually matched the query.


def test_zero_overlap_results_are_excluded_even_if_top_k_requests_more():
    results = [
        _make_result("video", "First at 10 a hit and run caught on camera the vehicle"),
        _make_result("neso1", "Clarity matters but so does urgency once you know what you want"),
        _make_result("neso2", "Managing yourself can often be achieved through discipline"),
        _make_result("neso3", "My recommendation is simple learn from a human mentor"),
    ]
    reranker = OverlapReranker()  # default min_score=1

    reranked = reranker.rerank("What happened with the hit and run?", results, top_k=4)

    # only the video chunk shares any query terms ("hit", "run") — the
    # three Neso-style chunks share zero and must NOT be padded in
    assert len(reranked) == 1
    assert reranked[0].chunk.chunk_id == "video"


def test_min_score_zero_disables_filtering_entirely():
    results = [
        _make_result("a", "zero overlap with the query at all"),
        _make_result("b", "also zero overlap here"),
    ]
    reranker = OverlapReranker(min_score=0)  # explicit opt-out of filtering

    reranked = reranker.rerank("completely different topic", results, top_k=2)

    assert len(reranked) == 2  # nothing excluded when min_score=0


def test_custom_min_score_requires_stronger_overlap():
    results = [
        _make_result("weak", "kafka mentioned once"),  # 1 shared term: "kafka"
        _make_result("strong", "kafka kafka distributed partitions brokers"),  # several shared terms
    ]
    reranker = OverlapReranker(min_score=2)  # require at least 2 overlapping terms

    reranked = reranker.rerank("kafka distributed partitions", results, top_k=2)

    chunk_ids = [r.chunk.chunk_id for r in reranked]
    assert "weak" not in chunk_ids  # only 1 overlapping term — below the floor
    assert "strong" in chunk_ids


def test_get_reranker_factory_passes_through_custom_min_score():
    reranker = get_reranker("overlap", min_score=5)
    assert reranker._min_score == 5


def test_get_reranker_factory_uses_sensible_default_when_not_specified():
    reranker = get_reranker("overlap")
    assert reranker._min_score == 1.0

def test_apply_floor_true_is_the_default_and_matches_old_behavior():
    results = [_make_result("a", "completely irrelevant text with no overlap")]
    reranker = OverlapReranker()

    reranked = reranker.rerank("unrelated query terms", results, top_k=4)

    assert reranked == []


def test_apply_floor_false_keeps_zero_overlap_results():
    video_chunk_text = (
        "First at 10 a hit and run caught on camera the vehicle at the "
        "center of this crash stolen from an 80 year old woman"
    )
    results = [_make_result("video", video_chunk_text)]
    reranker = OverlapReranker()

    without_floor = reranker.rerank("summarize this", results, top_k=4, apply_floor=False)
    with_floor = reranker.rerank("summarize this", results, top_k=4, apply_floor=True)

    assert with_floor == []
    assert len(without_floor) == 1
    assert without_floor[0].chunk.chunk_id == "video"

def test_shared_stopwords_alone_do_not_count_as_overlap():
    """Regression test for a real gap found while testing the min_score fix
    itself: a query and a chunk sharing ONLY a common word like "what" or
    "and" would satisfy min_score=1 without carrying any real relevance
    signal. Significant-word overlap should be required, not any overlap.
    """
    results = [
        _make_result(
            "irrelevant", "Clarity matters but so does urgency once you know what you want"
        ),
    ]
    reranker = OverlapReranker()  # default min_score=1

    # shares only "what" with "irrelevant" above — a stopword, not a
    # meaningful match
    reranked = reranker.rerank("What happened with the hit and run?", results, top_k=4)

    assert reranked == []