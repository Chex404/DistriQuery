from distriquery.embedder import HashingEmbedder
from distriquery.semantic_cache import SemanticCache


def _cache(threshold=0.99):
    return SemanticCache(HashingEmbedder(dim=128), similarity_threshold=threshold)


def test_identical_question_same_corpus_version_is_a_hit():
    cache = _cache()
    cache.put("what is the weather forecast", "Rain this weekend", current_corpus_version=1)

    result = cache.get("what is the weather forecast", current_corpus_version=1)

    assert result == "Rain this weekend"


def test_identical_question_but_corpus_changed_is_a_miss():
    """The key invalidation property this cache exists to solve."""
    cache = _cache()
    cache.put("what is the weather forecast", "Rain this weekend", current_corpus_version=1)

    result = cache.get("what is the weather forecast", current_corpus_version=2)

    assert result is None


def test_completely_different_question_is_a_miss():
    cache = _cache()
    cache.put("what is the weather forecast", "Rain this weekend", current_corpus_version=1)

    result = cache.get("what is the capital of france", current_corpus_version=1)

    assert result is None


def test_empty_cache_is_always_a_miss():
    cache = _cache()

    assert cache.get("anything", current_corpus_version=1) is None


def test_multiple_entries_returns_the_best_match():
    cache = _cache(threshold=0.5)
    cache.put("completely unrelated topic entirely", "answer A", current_corpus_version=1)
    cache.put("what is the weather forecast", "answer B", current_corpus_version=1)

    result = cache.get("what is the weather forecast", current_corpus_version=1)

    assert result == "answer B"


def test_len_reflects_number_of_cached_entries():
    cache = _cache()
    assert len(cache) == 0

    cache.put("q1", "a1", current_corpus_version=1)
    cache.put("q2", "a2", current_corpus_version=1)

    assert len(cache) == 2


def test_different_tenants_use_separate_cache_instances():
    """Not tested here directly (Pipeline owns one cache per tenant, same
    as every other per-tenant component) — this test just documents the
    expectation: a SemanticCache has no tenant concept of its own at all,
    isolation comes entirely from Pipeline giving each tenant its own
    instance, the same structural pattern as vector_store isolation.
    """
    cache_a = _cache()
    cache_b = _cache()

    cache_a.put("shared question text", "tenant A's answer", current_corpus_version=1)

    assert cache_b.get("shared question text", current_corpus_version=1) is None

def test_semantic_cache_uses_corpus_size_not_an_in_memory_counter(tmp_path):
    """Regression test for a real cross-process bug: the first version of
    this cache used a Pipeline-local corpus_version integer, which only
    ever changes in whichever process calls ingest_document() - the
    WORKER, never the API server that actually serves /query. Since each
    process holds its own separate Pipeline instance with its own
    separate memory, the API server's cache would never see the
    invalidation at all. Fixed by using len(vector_store) instead, which
    queries the REAL, shared vector store fresh every time - correctly
    reflecting a DIFFERENT process's writes, the same way Qdrant already
    makes a worker's writes visible to the API's reads for retrieval.
    """
    from distriquery.pipeline import Pipeline
    from distriquery.test_support import test_settings
    from distriquery.vectorstore import InMemoryVectorStore

    # One SHARED vector store, simulating the one real Qdrant collection
    # an API-server process and a worker process would both actually
    # point at.
    shared_vector_store = InMemoryVectorStore()
    settings = test_settings(semantic_cache_enabled=True, semantic_cache_threshold=0.9)

    # Pipeline "A" simulates the API server's own Pipeline instance.
    pipeline_a = Pipeline(settings=settings, vector_store=shared_vector_store)

    doc_path = tmp_path / "doc1.txt"
    doc_path.write_text("Kafka is a distributed event streaming platform.")
    pipeline_a.ingest_document(str(doc_path))

    first_answer = pipeline_a.answer("What is Kafka?")
    assert first_answer.retrieval.cache_hit is False

    second_answer = pipeline_a.answer("What is Kafka?")
    assert second_answer.retrieval.cache_hit is True  # same corpus, correctly cached

    # Pipeline "B" simulates a SEPARATE process (the worker) ingesting
    # something new into the SAME shared vector store - pipeline_a has no
    # idea this happened, except via the shared vector store itself.
    pipeline_b = Pipeline(settings=settings, vector_store=shared_vector_store)
    doc_path_2 = tmp_path / "doc2.txt"
    doc_path_2.write_text("Qdrant is a vector database used for similarity search.")
    pipeline_b.ingest_document(str(doc_path_2))

    # pipeline_a's cache must now correctly detect the corpus changed
    # (via len(shared_vector_store) growing), even though pipeline_a
    # itself never called ingest_document() again.
    third_answer = pipeline_a.answer("What is Kafka?")
    assert third_answer.retrieval.cache_hit is False

def test_stale_entry_does_not_shadow_fresh_entry():
    """Regression: an old-corpus entry must not win the lookup and hide a valid one."""
    cache = _cache()
    cache.put("what is the weather forecast", "old", current_corpus_version=1)
    cache.put("what is the weather forecast", "new", current_corpus_version=2)

    assert cache.get("what is the weather forecast", current_corpus_version=2) == "new"


def test_put_drops_entries_from_other_corpus_versions():
    cache = _cache()
    cache.put("question one", "a", current_corpus_version=1)
    cache.put("question two", "b", current_corpus_version=2)

    assert len(cache) == 1


def test_cache_is_bounded():
    cache = SemanticCache(HashingEmbedder(dim=128), similarity_threshold=0.99, max_entries=3)
    for i in range(10):
        cache.put(f"distinct question number {i}", i, current_corpus_version=1)

    assert len(cache) == 3


def test_different_options_do_not_share_an_entry():
    cache = _cache()
    cache.put("what is the weather forecast", "agent answer", 1, options=(None, None, True))

    assert cache.get("what is the weather forecast", 1, options=(None, None, False)) is None
    assert cache.get("what is the weather forecast", 1, options=(None, None, True)) == "agent answer"


def test_same_chunk_count_edit_is_detected_via_shared_fingerprint(tmp_path):
    """An edit that keeps the chunk count must still invalidate the cache when the
    caller supplies a shared-state fingerprint (the API passes document versions)."""
    from distriquery.pipeline import Pipeline
    from distriquery.test_support import test_settings

    pipeline = Pipeline(settings=test_settings(semantic_cache_enabled=True, semantic_cache_threshold=0.9))
    doc = tmp_path / "doc.txt"
    doc.write_text("Kafka is a distributed event streaming platform.")
    pipeline.ingest_document(str(doc))

    first = pipeline.answer("What is Kafka?", corpus_fingerprint=(1, 1))
    assert first.retrieval.cache_hit is False
    assert pipeline.answer("What is Kafka?", corpus_fingerprint=(1, 1)).retrieval.cache_hit is True

    # document version bumped (re-upload), chunk count unchanged
    assert pipeline.answer("What is Kafka?", corpus_fingerprint=(1, 2)).retrieval.cache_hit is False


def test_cache_hit_reports_measured_lookup_latency(tmp_path):
    from distriquery.pipeline import Pipeline
    from distriquery.test_support import test_settings

    pipeline = Pipeline(settings=test_settings(semantic_cache_enabled=True, semantic_cache_threshold=0.9))
    doc = tmp_path / "doc.txt"
    doc.write_text("Kafka is a distributed event streaming platform.")
    pipeline.ingest_document(str(doc))

    pipeline.answer("What is Kafka?")
    hit = pipeline.answer("What is Kafka?")

    assert hit.retrieval.cache_hit is True
    assert hit.metrics["latency_ms"]["retrieval"] > 0.0
    assert hit.metrics["latency_ms"]["generation"] == 0.0
