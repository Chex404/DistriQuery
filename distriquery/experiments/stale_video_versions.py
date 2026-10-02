"""
EXPERIMENT: Stale Document Versions, Video Content (shrinking re-ingestion)

Extends the original stale_versions.py finding to video ingestion
specifically. Text and video content take different paths through the
pipeline (ingest_document() vs ingest_video()), but both call
delete_by_source() before adding new chunks — this experiment confirms
that fix holds for video re-ingestion too, not just text.

HYPOTHESIS
    Since ingest_video() calls delete_by_source() before adding new
    chunks — the same fix applied to ingest_document() after the
    original stale_versions.py experiment found the text-document bug —
    re-ingesting a SHORTER video at the same path should correctly leave
    no orphaned chunks behind, mirroring the already-fixed text behavior
    rather than reproducing the original bug.

SETUP
    Ingest a LONG fake video (4 segments -> 4 chunks), then a much
    SHORTER fake video (1 segment -> 1 chunk) at the exact same path.
    Uses FakeTranscriber with controlled script content — no real
    Whisper/ffmpeg needed, and no real video file either.

VARIABLES
    Long version: 4 chunks. Short version: 1 chunk. Same source path.

METRICS
    ingest_video()'s return value vs. len(vector_store) after the
    second ingest.

Usage:
    python -m distriquery.experiments.stale_video_versions
"""

from distriquery.experiments.harness import experiment_settings
from distriquery.pipeline import Pipeline
from distriquery.video.transcriber import FakeTranscriber

FAKE_VIDEO_PATH = "fake_lecture.mp4"

LONG_SCRIPT = (
    "This is the first segment of a long lecture recording. "
    "This is the second distinct segment covering a different topic. "
    "This is the third segment, continuing the lecture further. "
    "This is the fourth and final segment of the long version."
)
SHORT_SCRIPT = "This is the only segment of the short, trimmed version."


def main():
    print(__doc__)

    settings = experiment_settings()
    settings.video_chunk_duration = 1.0  # forces each sentence into its own chunk
    pipeline = Pipeline(settings=settings)

    print("RESULTS")
    long_transcriber = FakeTranscriber(script=LONG_SCRIPT)
    chunk_count_v1 = pipeline.ingest_video(FAKE_VIDEO_PATH, transcriber=long_transcriber)
    stored_after_v1 = len(pipeline.vector_store)
    print(
        f"  v1 (long):  ingest_video() returned {chunk_count_v1} chunks, "
        f"vector_store now has {stored_after_v1} chunks total"
    )

    short_transcriber = FakeTranscriber(script=SHORT_SCRIPT)
    chunk_count_v2 = pipeline.ingest_video(FAKE_VIDEO_PATH, transcriber=short_transcriber)
    stored_after_v2 = len(pipeline.vector_store)
    print(
        f"  v2 (short): ingest_video() returned {chunk_count_v2} chunks, "
        f"vector_store now has {stored_after_v2} chunks total"
    )

    if stored_after_v2 > chunk_count_v2:
        orphaned = stored_after_v2 - chunk_count_v2
        print(
            f"\nINTERPRETATION\n"
            f"    UNEXPECTED: {orphaned} chunk(s) from the OLD, longer video version\n"
            f"    are still sitting in the vector store after re-ingesting a shorter\n"
            f"    version at the same path. This would mean the delete_by_source()\n"
            f"    fix does NOT generalize to video content the way it was assumed to."
        )
    else:
        print(
            "\nINTERPRETATION\n"
            "    CONFIRMED: vector_store's chunk count correctly matches the new,\n"
            "    shorter video — no orphaned chunks remain. The delete_by_source()\n"
            "    fix, originally found and applied for text documents, generalizes\n"
            "    correctly to video re-ingestion with no additional changes needed —\n"
            "    both content types flow through the same vector-store write path."
        )


if __name__ == "__main__":
    main()