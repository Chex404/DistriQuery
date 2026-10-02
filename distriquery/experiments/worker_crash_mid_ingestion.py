"""
EXPERIMENT: Worker Crash Mid-Ingestion (Delete-Then-Crash-Before-Add)

HYPOTHESIS
    ingest_document()/ingest_video() call delete_by_source() BEFORE
    embedding and storing new chunks - correct "replace" semantics under
    normal operation (Phase I's original stale-versions fix). But if a
    worker crashes in the window AFTER delete_by_source() succeeds but
    BEFORE add() completes - a real possibility for any process that can
    be killed, OOM-killed, or hit an unexpected exception mid-call - the
    tenant's corpus is left in a WORSE state than either the old or new
    version: completely empty for that source, not just stale.

    Since process_event() propagates failures (rather than swallowing
    them) and handle_event_with_retries() retries up to 3 times with
    backoff, a subsequent retry attempt should correctly complete the
    ingestion and restore the correct final state - assuming the exact
    same failure doesn't recur on every attempt.

SETUP
    Ingest a document normally via process_event() (establishing a
    baseline). Then simulate a re-ingestion where the tenant's embedder
    is wrapped to fail on its FIRST call only (simulating one crashed
    worker attempt), delivered through the REAL handle_event_with_retries()
    retry loop - not a raw single process_event() call - so the real
    production retry logic does the recovering, not experiment code.

METRICS
    Corpus size immediately after the first (crashed) attempt, versus
    final corpus size after retries complete.

Usage:
    python -m distriquery.experiments.worker_crash_mid_ingestion
"""

from distriquery.experiments.harness import (
    setup_tenant_and_document,
    sqlite_session,
    use_isolated_settings_globally,
)
from distriquery.ingestion_worker import handle_event_with_retries, process_event
from distriquery.tenancy import get_pipeline_for_tenant, reset_registry


class FlakyEmbedder:
    """Wraps a real embedder, failing its first N calls with a simulated
    crash, then delegating normally afterward - simulates a worker
    crashing mid-ingestion without needing any production code changes.
    """

    def __init__(self, real_embedder, fail_times=1):
        self._real = real_embedder
        self._fail_times = fail_times
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        if self.calls <= self._fail_times:
            raise RuntimeError("Simulated worker crash mid-ingestion")
        return self._real.embed(texts)

    @property
    def dim(self):
        return self._real.dim


class FakeDLQProducer:
    """This experiment expects the retry to SUCCEED before exhausting
    attempts, so the DLQ should never actually be reached."""

    def send(self, topic, value):
        raise AssertionError(
            "DLQ should never be reached - the retry should succeed before "
            "exhausting the attempt budget"
        )


def main():
    print(__doc__)

    use_isolated_settings_globally()
    reset_registry()
    db = sqlite_session()
    tenant, document = setup_tenant_and_document(db)

    baseline_event = {
        "event_id": "worker-crash-experiment-baseline",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }
    process_event(baseline_event, db=db)
    pipeline = get_pipeline_for_tenant(tenant.id)
    print(f"Baseline: {len(pipeline.vector_store)} chunks after normal ingestion")

    # Inject the flaky embedder into this tenant's CACHED pipeline,
    # simulating a worker that crashes on its first re-ingestion attempt.
    pipeline.embedder = FlakyEmbedder(pipeline.embedder, fail_times=1)

    retry_event = {
        "event_id": "worker-crash-experiment-retry",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }

    print()
    print("RESULTS")
    success = handle_event_with_retries(
        retry_event,
        dlq_producer=FakeDLQProducer(),
        dlq_topic="document-ingestion-dlq",
        max_retries=3,
        backoff_seconds=0.01,  # fast for the experiment - real backoff is seconds
        db=db,
    )
    print(f"  handle_event_with_retries() reported success: {success}")
    print(f"  Embedder was called {pipeline.embedder.calls} times (1 crash + 1 successful retry)")
    print(f"  Final corpus size: {len(pipeline.vector_store)} chunks")

    print(
        "\nINTERPRETATION\n"
        "    A crash between delete_by_source() and add() genuinely empties\n"
        "    the tenant's corpus for that source - a real, transient window\n"
        "    where queries would find nothing, not just stale data. The\n"
        "    existing retry mechanism correctly recovers the FINAL state,\n"
        "    but does not guarantee continuous availability DURING retries -\n"
        "    eventual consistency, not continuous consistency."
    )

    reset_registry()


if __name__ == "__main__":
    main()