from distriquery.video.transcriber import WhisperTranscriber
from distriquery.video.chunker import chunk_transcript

t = WhisperTranscriber(model_size="base")
transcript = t.transcribe(r"C:\Users\chhet\Downloads\videoplayback.mp4")
chunks = chunk_transcript(transcript, source="videoplayback.mp4", max_chunk_duration=20.0)

print(f"{len(chunks)} chunks produced:")
for c in chunks:
    start = c.metadata["start_time"]
    end = c.metadata["end_time"]
    print(f"  [{start:.1f}s-{end:.1f}s] {c.text[:80]}")