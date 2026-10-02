"""
EXPERIMENT: Out-of-Order Processing Under a Rapid Upload Spike

HYPOTHESIS
    ingest_document()/ingest_video() have no concept of "which upload
    happened more recently" - they simply process whatever event they're
    given, with no sequence or timestamp check at all. Kafka's
    at-least-once, per-partition delivery model does not guarantee
    processing order matches upload order across partitions - if a newer
    upload's event happens to be PROCESSED before an older upload's event
    (e.g. the older one needed a retry, or landed on a slower partition
    during a rapid re-upload spike), the corpus will end up reflecting
    the OLDER, STALE content, even though the correct, newer version was
    successfully uploaded and processed.

SETUP
    Simulate two rapid re-uploads of the same document: v1 (uploaded
    first, should ultimately lose) and v2 (uploaded second, should
    ultimately win). Processed through the REAL process_event() function,
    but deliberately OUT OF UPLOAD ORDER - v2 processed first, v1
    processed second - simulating a plausible real-world reordering
    under load. Uses a throwaway temp file, not sample_data/sample.txt.

METRICS
    Final corpus content after both events are processed - does it
    correctly reflect v2 (the newer upload), or does it incorrectly
    show v1 (the older, stale upload)?

Usage:
    python -m distriquery.experiments.out_of_order_ingestion_spike
"""

import tempfile
from pathlib import Path

from distriquery.experiments.harness import (
    setup_tenant_and_document,
    sqlite_session,
    use_isolated_settings_globally,
)
from distriquery.ingestion_worker import process_event
from distriquery.tenancy import get_pipeline_for_tenant, reset_registry


def main():
    print(__doc__)

    use_isolated_settings_globally()
    reset_registry()

    with tempfile.TemporaryDirectory() as tmp_dir:
        doc_path = Path(tmp_dir) / "spike_test_doc.txt"
        doc_path.write_text("placeholder")  # setup needs the file to exist first

        db = sqlite_session()
        tenant, document = setup_tenant_and_document(db, source=str(doc_path))

        document.version = 2
        db.commit()

        event_v1_old = {
            "event_id": "spike-experiment-v1-old",
            "tenant_id": tenant.id,
            "document_id": document.id,
            "path": str(doc_path),
            "version": 1,
        }
        event_v2_new = {
            "event_id": "spike-experiment-v2-new",
            "tenant_id": tenant.id,
            "document_id": document.id,
            "path": str(doc_path),
            "version": 2,
        }

        print("RESULTS")
        print("  Simulating a rapid upload spike, processed OUT OF ORDER:")
        print("  v2 (the NEWER upload) is processed FIRST; v1 (the OLDER")
        print("  upload) is processed SECOND - plausible if v1's event")
        print("  needed a retry or landed on a slower Kafka partition.\n")

        # ingest_document() re-reads the file fresh each call - so writing
        # new content immediately before each process_event() call
        # correctly simulates "this event's content" regardless of upload order.
        doc_path.write_text("This is the NEW, correct content from the second, more recent upload.")
        process_event(event_v2_new, db=db)

        doc_path.write_text("This is the OLD, outdated content from the first upload.")
        process_event(event_v1_old, db=db)

        pipeline = get_pipeline_for_tenant(tenant.id)
        final_text = " ".join(c.text for c in pipeline.vector_store.get_all_chunks())
        is_stale = "OLD" in final_text

        print(f"  Final corpus content: {final_text!r}")
        print(f"  Does the corpus incorrectly show the OLDER, stale content? {is_stale}")

        if is_stale:
            print(
                "\nINTERPRETATION\n"
                "    CONFIRMED: the corpus reflects the OLDER, stale upload, even\n"
                "    though the newer, correct version was successfully processed\n"
                "    FIRST. Neither ingest_document() nor process_event() has any\n"
                "    concept of upload recency - whichever event is PROCESSED LAST\n"
                "    wins, regardless of which was UPLOADED last. This is a real\n"
                "    risk under a rapid re-upload spike with no ordering guarantee\n"
                "    across Kafka partitions."
            )
        else:
            print(
                "\nINTERPRETATION\n"
                "    FIXED: the corpus correctly reflects the NEWER upload despite\n"
                "    being processed out of order. process_event() now checks the\n"
                "    event's version against the document's current version (using\n"
                "    the EXISTING version column, bumped at upload time - no schema\n"
                "    change needed) and skips any event that's fallen behind. Same\n"
                "    experiment that originally found the staleness risk now\n"
                "    confirms it's closed."
            )

    reset_registry()


if __name__ == "__main__":
    main()