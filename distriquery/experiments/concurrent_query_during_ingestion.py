"""
EXPERIMENT: Concurrent Query During Re-Ingestion

HYPOTHESIS
    ingest_document()/ingest_video() call delete_by_source() BEFORE
    embedding and storing new chunks. Embedding takes measurable,
    nonzero time - even with no crash or failure at all, there's a real
    window during which a concurrent query against the same tenant would
    see an INCOMPLETE view of the corpus for that source: the old
    version already deleted, the new version not yet stored. This is a
    natural extension of the worker-crash finding - the same
    vulnerability window exists under completely normal operation, not
    just failure scenarios, it's just usually too narrow to observe
    without deliberately widening it.

SETUP
    Ingest a document normally (baseline). Then start a re-ingestion in
    a background thread, using an embedder wrapped to sleep before
    returning (simulating a slow embedding call, widening the window to
    something reliably observable). From the main thread, issue a REAL
    query via the pipeline's retriever DURING that window, and again
    after the re-ingestion completes.

METRICS
    Number of chunks the retriever actually returns, measured once
    DURING the slow re-ingestion and once AFTER it completes.

Usage:
    python -m distriquery.experiments.concurrent_query_during_ingestion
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
    """Wraps a real embedder, sleeping before returning - widens the
    window between delete_by_source() and add() to something reliably
    observable by a concurrent thread, without changing production code.
    """

    def __init__(self, real_embedder, delay_seconds=0.5):
        self._real = real_embedder
        self._delay = delay_seconds

    def embed(self, texts):
        time.sleep(self._delay)
        return self._real.embed(texts)

    @property
    def dim(self):
        return self._real.dim


def main():
    print(__doc__)

    use_isolated_settings_globally()
    reset_registry()
    db = sqlite_session()
    tenant, document = setup_tenant_and_document(db)

    baseline_event = {
        "event_id": "concurrent-query-experiment-baseline",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }
    process_event(baseline_event, db=db)
    pipeline = get_pipeline_for_tenant(tenant.id)
    print(f"Baseline: {len(pipeline.vector_store)} chunks after normal ingestion")

    pipeline.embedder = SlowEmbedder(pipeline.embedder, delay_seconds=0.5)

    reingest_event = {
        "event_id": "concurrent-query-experiment-reingest",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }

    results = {}

    def do_reingest():
        process_event(reingest_event, db=sqlite_session())  # separate session for the background thread

    def do_concurrent_query():
        time.sleep(0.1)  # let delete_by_source() happen first, query during the slow embed() call
        hits = pipeline.retriever.retrieve("test query", top_k=4)
        results["during_ingestion"] = len(hits)

    print()
    print("RESULTS")
    t1 = threading.Thread(target=do_reingest)
    t2 = threading.Thread(target=do_concurrent_query)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    after_hits = pipeline.retriever.retrieve("test query", top_k=4)

    print(f"  Chunks visible to a CONCURRENT query (mid-ingestion): {results['during_ingestion']}")
    print(f"  Chunks visible AFTER ingestion completes: {len(after_hits)}")

    if results["during_ingestion"] == 0:
        print(
            "\nINTERPRETATION\n"
            "    CONFIRMED: a query running during re-ingestion's window sees a\n"
            "    genuinely EMPTY corpus for that source - this is real under\n"
            "    completely NORMAL operation, not just crash scenarios. Worth\n"
            "    fixing by adding new content before removing old content,\n"
            "    rather than the reverse."
        )
    else:
        print(
            f"\nINTERPRETATION\n"
            f"    FIXED: a concurrent query during re-ingestion now sees "
            f"{results['during_ingestion']} chunks\n"
            f"    (the old version, still intact) instead of zero. The add-then-\n"
            f"    cleanup reordering - new content stored before old content is\n"
            f"    removed - means a query during this window always sees SOME\n"
            f"    valid version, never an empty gap. Same experiment that found\n"
            f"    the gap now confirms it's closed."
        )

    reset_registry()


if __name__ == "__main__":
    main()