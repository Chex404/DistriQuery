from distriquery.config import Settings
from distriquery.pipeline import Pipeline
from distriquery.vectorstore import InMemoryVectorStore

from distriquery.test_support import test_settings as _test_settings

def test_ingest_document_returns_chunk_count(tmp_path):
    file_path = tmp_path / "doc.txt"
    file_path.write_text("Kafka is a distributed event streaming platform. " * 20)

    pipeline = Pipeline(settings=_test_settings())
    chunk_count = pipeline.ingest_document(str(file_path))

    assert chunk_count > 0
    assert len(pipeline.vector_store) == chunk_count


def test_answer_returns_full_payload_shape(tmp_path):
    file_path = tmp_path / "doc.txt"
    file_path.write_text(
        "The query planner decides between direct, hybrid, multi-hop, and tool retrieval."
    )

    pipeline = Pipeline(settings=_test_settings())
    pipeline.ingest_document(str(file_path))

    payload = pipeline.answer("What does the query planner decide between?")

    assert payload.answer
    assert isinstance(payload.citations, list)
    assert len(payload.citations) > 0
    assert payload.retrieval.strategy == "hybrid"
    assert payload.retrieval.reranked is True
    assert "latency_ms" in payload.metrics
    assert "rerank" in payload.metrics["latency_ms"]

def test_answer_with_rerank_false_skips_reranking(tmp_path):
    file_path = tmp_path / "doc.txt"
    file_path.write_text(
        "The query planner decides between direct, hybrid, multi-hop, and tool retrieval."
    )

    pipeline = Pipeline(settings=_test_settings())
    pipeline.ingest_document(str(file_path))

    payload = pipeline.answer("What does the query planner decide between?", rerank=False)

    assert payload.retrieval.reranked is False
    assert payload.metrics["latency_ms"]["rerank"] == 0.0

def test_answer_on_empty_pipeline_does_not_crash():
    pipeline = Pipeline(settings=_test_settings())

    payload = pipeline.answer("anything at all")

    assert payload.citations == []
    assert "couldn't find" in payload.answer.lower()


def test_to_dict_produces_json_serializable_structure(tmp_path):
    import json

    file_path = tmp_path / "doc.txt"
    file_path.write_text("Reranking uses a cross-encoder to re-score retrieved chunks.")

    pipeline = Pipeline(settings=_test_settings())
    pipeline.ingest_document(str(file_path))
    payload = pipeline.answer("What does reranking use?")

    json.dumps(payload.to_dict())

def test_explicitly_passed_empty_vector_store_is_not_silently_replaced():
    """Regression test for a real bug: `vector_store or InMemoryVectorStore()`
    looks correct but isn't — Python's `or` checks truthiness, and any
    VectorStore with 0 items is falsy (because VectorStore defines
    __len__). That silently discarded a perfectly valid, explicitly-passed
    empty store (e.g. a fresh QdrantVectorStore for a new tenant) and
    replaced it with a brand new InMemoryVectorStore instead.
    """
    explicit_store = InMemoryVectorStore()
    assert len(explicit_store) == 0

    pipeline = Pipeline(settings=_test_settings(), vector_store=explicit_store)

    assert pipeline.vector_store is explicit_store

def test_agent_disabled_by_default_even_for_a_tool_style_question(tmp_path):
    file_path = tmp_path / "doc.txt"
    file_path.write_text("Some content that has nothing to do with math.")

    pipeline = Pipeline(settings=_test_settings())
    pipeline.ingest_document(str(file_path))

    payload = pipeline.answer("What is 12 + 7?")

    assert payload.retrieval.strategy == "hybrid"


def test_agent_enabled_routes_arithmetic_to_calculator_tool():
    pipeline = Pipeline(settings=_test_settings())

    payload = pipeline.answer("What is 12 + 7?", use_agent=True)

    assert payload.retrieval.strategy == "tool"
    assert "19" in payload.answer
    assert payload.citations == []


def test_agent_enabled_routes_comparison_to_multi_hop(tmp_path):
    file_path = tmp_path / "doc.txt"
    file_path.write_text(
        "Kafka partitions events across brokers.\n\nQdrant stores and searches vectors."
    )

    pipeline = Pipeline(settings=_test_settings())
    pipeline.ingest_document(str(file_path))

    payload = pipeline.answer("Compare Kafka and Qdrant", use_agent=True)

    assert payload.retrieval.strategy == "multi_hop"


def test_agent_enabled_routes_plain_question_to_hybrid_unchanged(tmp_path):
    file_path = tmp_path / "doc.txt"
    file_path.write_text(
        "The query planner decides between direct, hybrid, multi-hop, and tool retrieval."
    )

    pipeline = Pipeline(settings=_test_settings())
    pipeline.ingest_document(str(file_path))

    payload = pipeline.answer("What does the query planner decide between?", use_agent=True)

    assert payload.retrieval.strategy == "hybrid"
    assert len(payload.citations) > 0

def test_reingesting_a_video_invalidates_its_stale_visual_index(tmp_path):
    """Regression test for a real gap found via a formal experiment
    (experiments/stale_visual_index_after_reupload.py): ingest_video()
    was written before the visual-index feature existed and had zero
    knowledge of it. Re-uploading a video's text content left any
    existing visual index completely untouched, silently serving frames
    from the OLD, superseded video. Fixed by having ingest_video()
    invalidate (remove) any existing visual index for that same path -
    failing safe (no visual citations until explicitly rebuilt) rather
    than failing stale (wrong visual citations).
    """
    from distriquery.video.transcriber import FakeTranscriber
    from distriquery.visual_index import FakeClipEncoder, VisualFrameIndex

    pipeline = Pipeline(settings=_test_settings())

    # Simulate a prior build_visual_index() call for this video.
    fake_video_path = "fake_video.mp4"
    stale_index = VisualFrameIndex(FakeClipEncoder())
    stale_index.add_frame(10.0, "frame_from_old_video.png")
    pipeline.visual_indexes[fake_video_path] = stale_index

    assert fake_video_path in pipeline.visual_indexes  # sanity check before the real call

    # Re-ingest TEXT content at the same path - simulating a real re-upload.
    pipeline.ingest_video(fake_video_path, transcriber=FakeTranscriber(script="New content entirely."))

    assert fake_video_path not in pipeline.visual_indexes

class _CapturingLLMClient:
    """Not a FakeLLMClient subclass, so Pipeline uses the real
    build_prompt -> generate path and the test can see the prompt."""
    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "stub answer"


def test_rewritten_query_drives_retrieval_but_original_question_reaches_generation(tmp_path):
    kafka_doc = tmp_path / "kafka.txt"
    kafka_doc.write_text("Kafka partitions events across brokers.")
    pasta_doc = tmp_path / "pasta.txt"
    pasta_doc.write_text("Completely unrelated sentence about cooking pasta.")

    class _FixedRewriter:
        def rewrite(self, question):
            return "kafka partitions brokers"

    llm = _CapturingLLMClient()
    pipeline = Pipeline(settings=_test_settings(), llm_client=llm)
    pipeline.ingest_document(str(kafka_doc))
    pipeline.ingest_document(str(pasta_doc))
    pipeline.query_rewriter = _FixedRewriter()

    payload = pipeline.answer("tell me about the thing", top_k=1, rerank=False)

    assert payload.retrieval.rewritten_query == "kafka partitions brokers"
    assert "kafka.txt" in payload.citations[0].source
    assert "tell me about the thing" in llm.prompts[0]
    assert "kafka partitions brokers" not in llm.prompts[0].lower()


def test_rewriter_refusal_falls_back_and_reports_no_rewrite(tmp_path):
    from distriquery.agents.query_rewriter import LLMQueryRewriter

    class _Refuser:
        def generate(self, prompt):
            return "I'm sorry but I can't help with that."

    doc = tmp_path / "doc.txt"
    doc.write_text("Kafka partitions events across brokers.")
    pipeline = Pipeline(settings=_test_settings())
    pipeline.ingest_document(str(doc))
    pipeline.query_rewriter = LLMQueryRewriter(_Refuser())

    payload = pipeline.answer("What does Kafka do?")

    assert payload.retrieval.rewritten_query is None


def test_rewriter_is_not_called_for_tool_routed_questions():
    class _ExplodingRewriter:
        def rewrite(self, question):
            raise AssertionError("rewriter should not run for tool-routed questions")

    pipeline = Pipeline(settings=_test_settings())
    pipeline.query_rewriter = _ExplodingRewriter()

    payload = pipeline.answer("What is 12 + 7?", use_agent=True)

    assert payload.retrieval.strategy == "tool"

def test_stale_visual_index_is_dropped_when_document_version_changes():
    from distriquery.pipeline import Pipeline
    from distriquery.test_support import test_settings

    pipeline = Pipeline(settings=test_settings())
    pipeline.visual_indexes["uploads/2/v.mp4"] = object()
    pipeline.visual_index_versions["uploads/2/v.mp4"] = 1

    # same version: kept
    assert pipeline.drop_stale_visual_indexes({"uploads/2/v.mp4": 1}) == []
    assert "uploads/2/v.mp4" in pipeline.visual_indexes

    # re-uploaded (version bumped by the API): dropped
    assert pipeline.drop_stale_visual_indexes({"uploads/2/v.mp4": 2}) == ["uploads/2/v.mp4"]
    assert "uploads/2/v.mp4" not in pipeline.visual_indexes
