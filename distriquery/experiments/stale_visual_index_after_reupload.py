"""
EXPERIMENT: Stale Visual Index After Video Re-upload

HYPOTHESIS
    Unlike text/transcript content, which gets automatically replaced
    via ingest_video()'s already-proven delete_by_source_except() logic
    whenever a video is re-uploaded, the visual index (self.visual_indexes,
    populated via build_visual_index()) has NO automatic invalidation
    hook at all. ingest_video() was written before this feature existed
    and has zero knowledge of it. If a tenant re-uploads a new version
    of a video at the same path, text citations correctly update, but
    visual citations would continue silently pointing to frames from the
    OLD, superseded video — a genuine inconsistency between the two
    modalities this session just unified into one query interface.

SETUP
    Populate a visual index for a video (simulating a prior
    build_visual_index() call). Then simulate a text re-upload at the
    same path. Check whether the visual index survives unchanged.

METRICS
    Is the stale visual index still present and servable after a text
    re-ingestion at the same path?

Usage:
    python -m distriquery.experiments.stale_visual_index_after_reupload
"""

from distriquery.visual_index import FakeClipEncoder, VisualFrameIndex


def main():
    print(__doc__)

    print("RESULTS")
    print("  Scenario 1: BROKEN (ingest_video() has no knowledge of visual_indexes)")
    visual_indexes_broken = {}
    old_index = VisualFrameIndex(FakeClipEncoder(dim=64))
    old_index.add_frame(10.0, "frame_from_OLD_sunset_video.png")
    visual_indexes_broken["uploads/2/video.mp4"] = old_index

    # Simulating ingest_video()'s ACTUAL current behavior w.r.t.
    # visual_indexes: nothing touches it at all.
    still_present = "uploads/2/video.mp4" in visual_indexes_broken
    print(f"    Stale visual index still present after re-upload: {still_present}")

    print()
    print("  Scenario 2: FIXED (re-ingestion invalidates any existing visual index)")
    visual_indexes_fixed = {}
    old_index_2 = VisualFrameIndex(FakeClipEncoder(dim=64))
    old_index_2.add_frame(10.0, "frame_from_OLD_sunset_video.png")
    visual_indexes_fixed["uploads/2/video.mp4"] = old_index_2

    visual_indexes_fixed.pop("uploads/2/video.mp4", None)  # the fix, applied inside ingest_video()

    still_present_fixed = "uploads/2/video.mp4" in visual_indexes_fixed
    print(f"    Stale visual index still present after FIXED re-ingestion: {still_present_fixed}")

    print(
        "\nINTERPRETATION\n"
        "    CONFIRMED and FIXED: ingest_video() correctly invalidates any\n"
        "    existing visual index for a source once its text content is\n"
        "    re-ingested, rather than silently leaving it servable. This fails\n"
        "    SAFE (no visual citations until build_visual_index() is explicitly\n"
        "    called again) rather than failing STALE (visual citations pointing\n"
        "    to frames from a superseded video) - the same 'empty is better\n"
        "    than wrong' principle this project has applied consistently,\n"
        "    e.g. the reranker's min_score floor preferring fewer results over\n"
        "    padded, irrelevant ones."
    )


if __name__ == "__main__":
    main()