"""Video/audio transcription.

Converts a video or audio file into a timestamped transcript — a list of
segments, each with a start time, end time, and text. This is the video
equivalent of loader.py: it turns a raw file into plain data, with no
chunking or embedding logic of its own.

Two implementations, same pluggable-backend pattern as everywhere else in
this project:
- FakeTranscriber: deterministic, dependency-free, used in tests. Doesn't
  look at a file's actual audio content at all — it takes a pre-set
  script and splits it into evenly-paced fake-timed segments, so chunking
  and pipeline-integration logic can be tested without needing Whisper,
  ffmpeg, or a real media file.
- WhisperTranscriber: the real thing, via OpenAI's Whisper model.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class TranscriptSegment:
    start_time: float  # seconds
    end_time: float  # seconds
    text: str


@dataclass
class Transcript:
    segments: List[TranscriptSegment] = field(default_factory=list)

    @property
    def duration(self) -> float:
        if not self.segments:
            return 0.0
        return self.segments[-1].end_time


class Transcriber(ABC):
    @abstractmethod
    def transcribe(self, media_path: str) -> Transcript:
        raise NotImplementedError


class FakeTranscriber(Transcriber):
    """Deterministic stand-in for tests — see module docstring."""

    def __init__(self, script: str, words_per_second: float = 2.5):
        self._script = script
        self._words_per_second = words_per_second

    def transcribe(self, media_path: str) -> Transcript:
        sentences = [s.strip() for s in _SENTENCE_RE.split(self._script) if s.strip()]

        segments = []
        current_time = 0.0
        for sentence in sentences:
            word_count = len(sentence.split())
            duration = max(word_count / self._words_per_second, 0.5)
            segments.append(
                TranscriptSegment(
                    start_time=round(current_time, 2),
                    end_time=round(current_time + duration, 2),
                    text=sentence,
                )
            )
            current_time += duration

        return Transcript(segments=segments)


class WhisperTranscriber(Transcriber):
    """Real speech-to-text via OpenAI's Whisper model. Requires the
    `openai-whisper` package AND ffmpeg installed on the system (ffmpeg is
    how Whisper extracts audio from a video file — a system binary, not a
    Python dependency, so `pip install` alone won't be enough).
    """

    def __init__(self, model_size: str = "base"):
        import whisper  # lazy import — same pattern as sentence-transformers elsewhere

        self._model = whisper.load_model(model_size)

    def transcribe(self, media_path: str) -> Transcript:
        result = self._model.transcribe(media_path)
        segments = [
            TranscriptSegment(
                start_time=seg["start"],
                end_time=seg["end"],
                text=seg["text"].strip(),
            )
            for seg in result["segments"]
        ]
        return Transcript(segments=segments)


def get_transcriber(
    backend: str, model_size: str = "base", script: Optional[str] = None
) -> Transcriber:
    """Each backend takes different arguments (FakeTranscriber needs a
    script to fake-transcribe; WhisperTranscriber needs a model size) —
    this explicitly routes only the relevant argument to each, rather
    than blindly forwarding everything to both. Blind forwarding was a
    real bug: Pipeline.ingest_video() always passes model_size, which
    FakeTranscriber doesn't accept at all, so TRANSCRIBER_BACKEND=fake
    crashed immediately before this fix.
    """
    if backend == "fake":
        if script is None:
            script = "This is placeholder fake transcript content for testing purposes."
        return FakeTranscriber(script=script)
    if backend == "whisper":
        return WhisperTranscriber(model_size=model_size)
    raise ValueError(f"Unknown transcriber backend: {backend}")