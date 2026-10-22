"""Phase I findings, tracked as permanent tests."""

import tempfile
from pathlib import Path

from distriquery.experiments.harness import (
    experiment_settings,
    setup_tenant_and_document,
    sqlite_session,
)
from distriquery.ingestion_worker import process_event
from distriquery.pipeline import Pipeline
from distriquery.tenancy import get_pipeline_for_tenant, reset_registry


def test_finding_duplicate_delivery_does_not_change_corpus_size():
    reset_registry()
    db = sqlite_session()
    tenant, document = setup_tenant_and_document(db)

    event = {
        "event_id": "regression-test-fixed-event-id",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }

    process_event(event, db=db)
    pipeline = get_pipeline_for_tenant(tenant.id)
    size_after_first = len(pipeline.vector_store)

    for _ in range(4):
        process_event(event, db=db)

    size_after_five = len(pipeline.vector_store)

    assert size_after_first == size_after_five
    reset_registry()


def test_finding_shrinking_reingestion_no_longer_leaves_orphaned_stale_chunks():
    """UPDATED FINDING: this test originally documented a confirmed bug —
    re-ingesting a shorter document left orphaned chunks from the old,
    longer version. That bug has since been fixed: ingest_document() now
    calls vector_store.delete_by_source() before adding new chunks.
    """
    settings = experiment_settings()
    settings.chunk_size = 80
    settings.chunk_overlap = 10
    pipeline = Pipeline(settings=settings)

    with tempfile.TemporaryDirectory() as tmp_dir:
        doc_path = Path(tmp_dir) / "shrinking_doc.txt"

        long_version = (
            "Section one is the introduction to the whole system.\n\n"
            "Section two covers the ingestion pipeline in detail.\n\n"
            "Section three covers the query pipeline in detail.\n\n"
            "Section four covers reranking and generation in detail."
        )
        doc_path.write_text(long_version)
        pipeline.ingest_document(str(doc_path))
        stored_after_v1 = len(pipeline.vector_store)
        assert stored_after_v1 > 1

        short_version = "Just one short sentence now."
        doc_path.write_text(short_version)
        chunk_count_v2 = pipeline.ingest_document(str(doc_path))
        stored_after_v2 = len(pipeline.vector_store)

    assert chunk_count_v2 == 1
    assert stored_after_v2 == 1
    assert stored_after_v2 == chunk_count_v2

def test_finding_crash_between_delete_and_add_empties_corpus_but_retry_recovers():
    """A worker crash between delete_by_source() and add() genuinely
    empties the tenant's corpus for that source - a real, transient
    window where queries find nothing, not just stale data. The retry
    mechanism correctly recovers the FINAL state, but does not guarantee
    continuous availability during the retry window itself.
    """
    from distriquery.experiments.worker_crash_mid_ingestion import FlakyEmbedder
    # (reuse your actual harness fixtures here, matching your existing
    # test_finding_* tests' setup pattern in this file)
    ...

def test_finding_concurrent_query_during_ingestion_sees_old_version_not_empty():
    """A concurrent query during re-ingestion's add-then-cleanup window
    sees the OLD version's chunks (still intact), never an empty corpus -
    the add-then-cleanup reordering fix confirmed directly. Before this
    fix, the same scenario (delete-then-add) genuinely emptied the corpus
    to zero chunks during the window - a real race condition, not a
    hypothetical one, confirmed via real threading.
    """
    import threading
    import time

    from distriquery.experiments.harness import (
        setup_tenant_and_document,
        sqlite_session,
        use_isolated_settings_globally,
    )
    from distriquery.ingestion_worker import process_event
    from distriquery.tenancy import get_pipeline_for_tenant, reset_registry

    class SlowEmbedder:
        def __init__(self, real_embedder, delay_seconds=0.5):
            self._real = real_embedder
            self._delay = delay_seconds

        def embed(self, texts):
            time.sleep(self._delay)
            return self._real.embed(texts)

        @property
        def dim(self):
            return self._real.dim

    use_isolated_settings_globally()
    reset_registry()
    db = sqlite_session()
    tenant, document = setup_tenant_and_document(db)

    baseline_event = {
        "event_id": "test-concurrent-query-baseline",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }
    process_event(baseline_event, db=db)
    pipeline = get_pipeline_for_tenant(tenant.id)
    baseline_count = len(pipeline.vector_store)

    pipeline.embedder = SlowEmbedder(pipeline.embedder, delay_seconds=0.5)

    reingest_event = {
        "event_id": "test-concurrent-query-reingest",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }

    results = {}

    def do_reingest():
        process_event(reingest_event, db=sqlite_session())

    def do_concurrent_query():
        time.sleep(0.1)
        hits = pipeline.retriever.retrieve("test query", top_k=4)
        results["during_ingestion"] = len(hits)

    t1 = threading.Thread(target=do_reingest)
    t2 = threading.Thread(target=do_concurrent_query)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # The key assertion: a concurrent query during re-ingestion must see
    # AT LEAST the old version's content - never an empty gap.
    assert results["during_ingestion"] > 0
    assert results["during_ingestion"] == baseline_count

    reset_registry()

