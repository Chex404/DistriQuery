from distriquery.video.chunker import chunk_transcript
from distriquery.video.transcriber import Transcript, TranscriptSegment


def _make_transcript(segments):
    return Transcript(segments=[TranscriptSegment(start_time=s, end_time=e, text=t) for s, e, t in segments])


def test_groups_segments_up_to_max_duration():
    transcript = _make_transcript(
        [
            (0, 5, "one"),
            (5, 10, "two"),
            (10, 15, "three"),
            (15, 20, "four"),
        ]
    )

    chunks = chunk_transcript(transcript, source="x.mp4", max_chunk_duration=12)

    # first chunk: 0-5 (one), can it add 5-10 (two)? 10-0=10 <= 12, yes.
    # can it add 10-15 (three)? 15-0=15 > 12, no -> flush at "one two"
    assert len(chunks) > 1
    assert chunks[0].text == "one two"


def test_never_splits_a_single_segment_even_if_it_exceeds_max_duration():
    transcript = _make_transcript([(0, 5, "short"), (5, 100, "one very long segment"), (100, 103, "short again")])

    chunks = chunk_transcript(transcript, source="x.mp4", max_chunk_duration=20)

    assert len(chunks) == 3
    assert chunks[1].text == "one very long segment"
    assert chunks[1].metadata["start_time"] == 5
    assert chunks[1].metadata["end_time"] == 100


def test_chunk_metadata_carries_start_and_end_time():
    transcript = _make_transcript([(0, 3, "hello"), (3, 6, "world")])

    chunks = chunk_transcript(transcript, source="x.mp4", max_chunk_duration=100)

    assert len(chunks) == 1
    assert chunks[0].metadata["start_time"] == 0
    assert chunks[0].metadata["end_time"] == 6
    assert chunks[0].text == "hello world"


def test_positions_are_sequential():
    transcript = _make_transcript([(0, 5, "a"), (5, 10, "b"), (10, 15, "c")])

    chunks = chunk_transcript(transcript, source="x.mp4", max_chunk_duration=3)

    positions = [c.position for c in chunks]
    assert positions == list(range(len(chunks)))


def test_chunk_ids_are_deterministic_for_same_source_and_position():
    transcript = _make_transcript([(0, 5, "a"), (5, 10, "b")])

    chunks_1 = chunk_transcript(transcript, source="lecture.mp4", max_chunk_duration=100)
    chunks_2 = chunk_transcript(transcript, source="lecture.mp4", max_chunk_duration=100)

    assert chunks_1[0].chunk_id == chunks_2[0].chunk_id


def test_video_chunk_ids_differ_from_text_chunk_ids_for_the_same_source_and_position():
    """Video and text chunk IDs use independent namespaces — even if a
    video and a text document happened to share a source path and
    position, their chunk_ids must not collide in the vector store.
    """
    from distriquery.chunker import Chunk as TextChunk
    import uuid

    video_transcript = _make_transcript([(0, 5, "same source name")])
    video_chunks = chunk_transcript(video_transcript, source="shared_name", max_chunk_duration=100)

    # Simulate what chunker.py's text chunker would produce for the same (source, position)
    text_chunk_id = str(uuid.uuid5(uuid.UUID("c9c8f8d4-2b1e-4a3f-9e1d-1a2b3c4d5e6f"), "shared_name:0"))

    assert video_chunks[0].chunk_id != text_chunk_id


def test_empty_transcript_produces_no_chunks():
    assert chunk_transcript(Transcript(segments=[]), source="x.mp4") == []