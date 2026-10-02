"""On-screen text extraction via OCR.

Complements audio transcription (transcriber.py) with VISUAL content —
slides, code, diagrams shown on screen that spoken narration alone
misses. Frames are extracted from the video at a fixed interval using
ffmpeg (the same system binary WhisperTranscriber's audio extraction
already depends on — no new system dependency), then each frame is run
through Tesseract OCR via pytesseract.

Two implementations, same pluggable-backend pattern as everywhere else
in this project:
- FakeOCR: deterministic, dependency-free, used in tests. Doesn't look
  at any actual video/frame content — returns a pre-set mapping of
  approximate timestamps to on-screen text.
- TesseractOCR: the real thing, via ffmpeg frame extraction + pytesseract.
  Requires ffmpeg (already a dependency of this project) AND Tesseract
  OCR installed as a system binary (not pip-installable alone), plus
  `pip install pytesseract pillow`.
"""

import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class OCRSegment:
    start_time: float
    end_time: float
    text: str


class OCRExtractor(ABC):
    @abstractmethod
    def extract(self, media_path: str) -> List[OCRSegment]:
        raise NotImplementedError


class FakeOCR(OCRExtractor):
    """Deterministic stand-in for tests — see module docstring. Takes a
    pre-set {approximate_time: on_screen_text} mapping; no real frame
    extraction or OCR happens at all.
    """

    def __init__(self, segments: Optional[Dict[float, str]] = None, window: float = 5.0):
        self._segments = segments or {}
        self._window = window

    def extract(self, media_path: str) -> List[OCRSegment]:
        return [
            OCRSegment(start_time=t, end_time=t + self._window, text=text)
            for t, text in sorted(self._segments.items())
        ]


class TesseractOCR(OCRExtractor):
    """Real on-screen text extraction — see module docstring."""

    def __init__(self, frame_interval_seconds: float = 10.0):
        self._frame_interval = frame_interval_seconds

    def extract(self, media_path: str) -> List[OCRSegment]:
        import pytesseract  # lazy import
        from PIL import Image  # lazy import

        with tempfile.TemporaryDirectory() as tmp_dir:
            frame_pattern = str(Path(tmp_dir) / "frame_%05d.png")
            subprocess.run(
                ["ffmpeg", "-i", media_path, "-vf", f"fps=1/{self._frame_interval}", frame_pattern],
                check=True,
                capture_output=True,
            )

            frame_files = sorted(Path(tmp_dir).glob("frame_*.png"))
            segments: List[OCRSegment] = []
            for i, frame_path in enumerate(frame_files):
                text = pytesseract.image_to_string(Image.open(frame_path)).strip()
                if text:  # skip frames with no detected text at all
                    start = i * self._frame_interval
                    end = start + self._frame_interval
                    segments.append(OCRSegment(start_time=start, end_time=end, text=text))

            return segments


def get_ocr_extractor(
    backend: str,
    frame_interval_seconds: float = 10.0,
    fake_segments: Optional[Dict[float, str]] = None,
) -> OCRExtractor:
    """Explicitly routes each backend's own relevant argument, rather than
    blindly forwarding — the same lesson already learned twice in this
    project (get_transcriber's model_size bug, get_llm_client's model
    bug), applied here proactively instead of waiting to rediscover it.
    """
    if backend == "fake":
        return FakeOCR(segments=fake_segments, window=frame_interval_seconds / 2)
    if backend == "tesseract":
        return TesseractOCR(frame_interval_seconds=frame_interval_seconds)
    raise ValueError(f"Unknown OCR backend: {backend}")