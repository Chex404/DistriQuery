"""Temporal chunking for video transcripts.

Text chunking (chunker.py) splits on structural boundaries — paragraphs,
then sentences. A video transcript already arrives pre-segmented (by
Whisper or any transcriber) into natural speech units with timestamps —
so "chunking" a transcript means GROUPING consecutive segments up to a
target duration, not splitting a blob of text. Segment boundaries play
the role paragraph breaks play for text: a chunk never splits a single
segment in half.

Each chunk reuses chunker.py's existing Chunk dataclass completely
unchanged — start_time and end_time live in Chunk.metadata. This is what
lets video chunks flow through the exact same embedder, vector store,
retriever, reranker, and generator as text chunks, with zero changes
required to any of them.
"""

import uuid
from typing import List

from distriquery.chunker import Chunk
from distriquery.video.transcriber import Transcript

# A different, independent namespace from chunker.py's text-chunk IDs, so
# a video chunk_id can never collide with a text chunk_id even if their
# (source, position) pairs happened to coincide.
_VIDEO_CHUNK_ID_NAMESPACE = uuid.UUID("7a6b5c4d-3e2f-41a0-9b8c-0d1e2f3a4b5c")


def chunk_transcript(
    transcript: Transcript,
    source: str,
    max_chunk_duration: float = 45.0,
) -> List[Chunk]:
    """Groups consecutive transcript segments into chunks of up to
    max_chunk_duration seconds each.
    """
    if not transcript.segments:
        return []

    def _flush(segments, position: int) -> Chunk:
        start_time = segments[0].start_time
        end_time = segments[-1].end_time
        text = " ".join(seg.text for seg in segments)
        chunk_id = str(uuid.uuid5(_VIDEO_CHUNK_ID_NAMESPACE, f"{source}:{position}"))
        return Chunk(
            chunk_id=chunk_id,
            text=text,
            source=source,
            position=position,
            metadata={"start_time": start_time, "end_time": end_time},
        )

    chunks: List[Chunk] = []
    current_segments = []
    position = 0

    for segment in transcript.segments:
        if not current_segments:
            current_segments = [segment]
            continue

        prospective_duration = segment.end_time - current_segments[0].start_time
        if prospective_duration > max_chunk_duration:
            chunks.append(_flush(current_segments, position))
            position += 1
            current_segments = [segment]
        else:
            current_segments.append(segment)

    if current_segments:
        chunks.append(_flush(current_segments, position))

    return chunks