from distriquery.video.enrich import enrich_transcript_with_ocr
from distriquery.video.ocr import OCRSegment
from distriquery.video.transcriber import Transcript, TranscriptSegment


def _make_transcript(segments):
    return Transcript(segments=[TranscriptSegment(start_time=s, end_time=e, text=t) for s, e, t in segments])


def test_ocr_text_merges_into_the_overlapping_segment_only():
    transcript = _make_transcript(
        [
            (0, 10, "Let's look at this function."),
            (10, 20, "Notice the edge case handling."),
        ]
    )
    ocr_segments = [OCRSegment(start_time=5.0, end_time=10.0, text="def calculate_total(items): ...")]

    enriched = enrich_transcript_with_ocr(transcript, ocr_segments)

    assert "calculate_total" in enriched.segments[0].text
    assert "calculate_total" not in enriched.segments[1].text


def test_segment_with_no_overlapping_ocr_is_left_unchanged():
    transcript = _make_transcript([(0, 10, "Just talking, no slide shown.")])

    enriched = enrich_transcript_with_ocr(transcript, ocr_segments=[])

    assert enriched.segments[0].text == "Just talking, no slide shown."


def test_no_ocr_segments_returns_original_transcript_object():
    transcript = _make_transcript([(0, 10, "text")])

    result = enrich_transcript_with_ocr(transcript, ocr_segments=[])

    assert result is transcript  # same object, not just equal — no unnecessary copy


def test_ocr_spanning_multiple_transcript_segments_merges_into_all_of_them():
    transcript = _make_transcript(
        [
            (0, 10, "First half of explanation."),
            (10, 20, "Second half of explanation."),
        ]
    )
    # A slide shown continuously across both transcript segments
    ocr_segments = [OCRSegment(start_time=0, end_time=20, text="persistent slide content")]

    enriched = enrich_transcript_with_ocr(transcript, ocr_segments)

    assert "persistent slide content" in enriched.segments[0].text
    assert "persistent slide content" in enriched.segments[1].text


def test_multiple_ocr_segments_overlapping_one_transcript_segment_all_get_included():
    transcript = _make_transcript([(0, 10, "spoken text")])
    ocr_segments = [
        OCRSegment(start_time=0, end_time=5, text="first slide"),
        OCRSegment(start_time=5, end_time=10, text="second slide"),
    ]

    enriched = enrich_transcript_with_ocr(transcript, ocr_segments)

    assert "first slide" in enriched.segments[0].text
    assert "second slide" in enriched.segments[0].text

def test_ocr_with_no_overlapping_transcript_segment_becomes_its_own_segment():
    transcript = _make_transcript([(15, 20, "Now as you can see here")])
    ocr_segments = [OCRSegment(start_time=0, end_time=15, text="def calculate_total(items): ...")]

    enriched = enrich_transcript_with_ocr(transcript, ocr_segments)

    assert len(enriched.segments) == 2
    assert any("calculate_total" in s.text for s in enriched.segments)
    assert enriched.segments[0].start_time == 0
    assert enriched.segments[1].start_time == 15

def test_enrichment_preserves_chunking_compatibility():
    """The whole point of this design: chunk_transcript() needs zero
    changes, since it only ever sees enriched Transcript/TranscriptSegment
    objects — identical in shape to unenriched ones.
    """
    from distriquery.video.chunker import chunk_transcript

    transcript = _make_transcript([(0, 10, "spoken text")])
    ocr_segments = [OCRSegment(start_time=0, end_time=10, text="on screen code")]

    enriched = enrich_transcript_with_ocr(transcript, ocr_segments)
    chunks = chunk_transcript(enriched, source="lecture.mp4", max_chunk_duration=100.0)

    assert len(chunks) == 1
    assert "on screen code" in chunks[0].text