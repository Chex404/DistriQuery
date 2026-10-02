"""Merges on-screen OCR text into audio transcript segments based on time
overlap, producing enriched segments whose text includes BOTH what was
said and what was shown on screen at that moment. This happens BEFORE
chunking (video/chunker.py) — which is why chunk_transcript() itself
needs ZERO changes: it only ever sees enriched Transcript objects, blind
to whether a segment's text came from audio, OCR, or both.
"""

from typing import List

from distriquery.video.ocr import OCRSegment
from distriquery.video.transcriber import Transcript, TranscriptSegment


def enrich_transcript_with_ocr(transcript: Transcript, ocr_segments: List[OCRSegment]) -> Transcript:
    """For each transcript segment, finds any OCR segments whose time
    range overlaps it at all, and appends their on-screen text to that
    segment's spoken text. A transcript segment with no overlapping OCR
    text is left completely unchanged (same object, not a copy).

    An OCR segment that overlaps NO transcript segment at all — a slide
    shown during a moment of silence, or on a video with no narration at
    all — becomes a standalone segment of its own, rather than being
    silently dropped. This was a real gap, found by testing this exact
    scenario directly: on-screen text shown before any speech started
    was discarded entirely in an earlier version of this function.
    """
    if not ocr_segments:
        return transcript

    enriched_segments = []
    used_ocr_indices = set()

    for seg in transcript.segments:
        overlapping = [
            (i, ocr)
            for i, ocr in enumerate(ocr_segments)
            if ocr.start_time < seg.end_time and ocr.end_time > seg.start_time
        ]
        if overlapping:
            used_ocr_indices.update(i for i, _ in overlapping)
            combined_text = (
                seg.text + " [On-screen text: " + " | ".join(ocr.text for _, ocr in overlapping) + "]"
            )
            enriched_segments.append(
                TranscriptSegment(start_time=seg.start_time, end_time=seg.end_time, text=combined_text)
            )
        else:
            enriched_segments.append(seg)

    for i, ocr in enumerate(ocr_segments):
        if i not in used_ocr_indices:
            enriched_segments.append(
                TranscriptSegment(
                    start_time=ocr.start_time,
                    end_time=ocr.end_time,
                    text=f"[On-screen text: {ocr.text}]",
                )
            )

    enriched_segments.sort(key=lambda s: s.start_time)
    return Transcript(segments=enriched_segments)