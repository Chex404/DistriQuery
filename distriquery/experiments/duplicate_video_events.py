"""
EXPERIMENT: Duplicate Kafka Events, Video Content

Extends the original duplicate_events.py finding to video ingestion
specifically. process_event() dispatches between ingest_document() and
ingest_video() based on content type (is_video_file()), but idempotency
itself — the ProcessedEvent ledger and deterministic chunk IDs — operates
ABOVE that split, not within it. This experiment confirms idempotency
holds identically for the video dispatch path, not just the text one
already confirmed.

HYPOTHESIS
    Since the ProcessedEvent dedup check and deterministic chunk IDs are
    applied before/independent of which ingest method process_event()
    calls, redelivering the same VIDEO-ingestion event should leave
    corpus size and retrieval quality unchanged — identically to the
    already-confirmed text-document result.

SETUP
    A single fake video (via FakeTranscriber, no real Whisper/ffmpeg
    needed) ingested via process_event() using a FIXED event_id, then
    redelivered several more times.

VARIABLES
    Cumulative deliveries of the identical event_id: 1, 2, 5

METRICS
    Corpus size and Precision@4/Recall@4/MRR after each round.

Usage:
    python -m distriquery.experiments.duplicate_video_events
"""

from distriquery.experiments.harness import (
    measure_quality,
    setup_tenant_and_document,
    sqlite_session,
    use_isolated_settings_globally,
)
from distriquery.ingestion_worker import process_event
from distriquery.tenancy import get_pipeline_for_tenant, reset_registry
from distriquery.evaluation.golden_dataset import VIDEO_GOLDEN_SET

FAKE_VIDEO_PATH = "fake_lecture.mp4"


def main():
    print(__doc__)

    # MUST come first — process_event() reads the global settings
    # singleton, which otherwise reflects your real .env (TRANSCRIBER_
    # BACKEND=whisper would try to load the real model for a fake path).
    use_isolated_settings_globally()
    reset_registry()
    db = sqlite_session()
    tenant, document = setup_tenant_and_document(db, source=FAKE_VIDEO_PATH)

    event = {
        "event_id": "duplicate-video-events-experiment-fixed-id",
        "tenant_id": tenant.id,
        "document_id": document.id,
        "path": document.source,
    }

    print("RESULTS")
    delivery_batches = [1, 1, 3]
    total_deliveries = 0

    for batch_size in delivery_batches:
        for _ in range(batch_size):
            process_event(event, db=db)
            total_deliveries += 1

        pipeline = get_pipeline_for_tenant(tenant.id)
        measure_quality(pipeline, label=f"after {total_deliveries} deliveries", golden_set=VIDEO_GOLDEN_SET)

    print(
        "\nINTERPRETATION\n"
        "    If corpus size and all three metrics stayed IDENTICAL across every\n"
        "    row above, idempotency held for video ingestion under real repeated\n"
        "    delivery — the same guarantee already confirmed for text documents,\n"
        "    now shown to hold for a second, structurally different content type."
    )

    reset_registry()


if __name__ == "__main__":
    main()