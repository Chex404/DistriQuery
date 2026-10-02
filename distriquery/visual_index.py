"""CLIP-based visual search — the one remaining piece of the original
Video-RAG literature review vision not yet built (Whisper transcription
and Tesseract OCR were built earlier; this completes the third leg).

Unlike OCR (which extracts readable text FROM an image, merged into the
existing text-chunk pipeline), CLIP lets you search by DESCRIBING what a
frame looks like, with no text needing to be visible in the frame at
all — "a whiteboard diagram," "a bar chart," "someone pointing at a
screen." CLIP embeds images and text into the SAME shared vector space,
so a text query can be compared directly against image embeddings via
cosine similarity.

This is deliberately kept as its OWN standalone search path
(VisualFrameIndex.search()), not merged into Pipeline's existing
hybrid-retrieval-then-generation flow — visual similarity search answers
a fundamentally different kind of question ("what does this look like")
than the existing text pipeline answers ("what does this say"), and
forcing them into one flow would be more confusing than two clean,
separate capabilities.

Same pluggable-backend pattern as everywhere else in this project:
- FakeClipEncoder: deterministic, dependency-free, used in tests.
- RealClipEncoder: the real thing, via sentence-transformers' CLIP
  support (already a project dependency — no new library needed).
  NOT exercised in this sandbox (no network access to Hugging Face Hub
  here) — first real test happens on your machine, same honest caveat
  as WhisperTranscriber, OllamaLLMClient, and TesseractOCR before it.
"""

import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np


class ClipEncoder(ABC):
    @abstractmethod
    def encode_image(self, image_path: str) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def encode_text(self, text: str) -> np.ndarray:
        raise NotImplementedError


class FakeClipEncoder(ClipEncoder):
    """Deterministic stand-in for tests — see module docstring. Uses a
    hash-based scheme on the IMAGE PATH itself (not real pixel content)
    as a stand-in for CLIP's real image understanding, so test frame
    paths with descriptive names (e.g. 'frame_whiteboard_diagram.png')
    behave sensibly without needing any real model or real images.
    """

    def __init__(self, dim: int = 64):
        self._dim = dim

    def _hash_encode(self, text: str) -> np.ndarray:
        import hashlib

        vec = np.zeros(self._dim)
        cleaned = text.lower().replace("_", " ").replace(".", " ").replace("/", " ").replace("\\", " ")
        for word in cleaned.split():
            h = int(hashlib.sha256(word.encode()).hexdigest()[:8], 16)
            vec[h % self._dim] += 1
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode_image(self, image_path: str) -> np.ndarray:
        return self._hash_encode(image_path)

    def encode_text(self, text: str) -> np.ndarray:
        return self._hash_encode(text)


class RealClipEncoder(ClipEncoder):
    """Real CLIP encoding via sentence-transformers — see module
    docstring for the honest "not yet tested here" caveat.
    """

    def __init__(self, model_name: str = "clip-ViT-B-32"):
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)

    def encode_image(self, image_path: str) -> np.ndarray:
        from PIL import Image  # lazy import

        return self._model.encode(Image.open(image_path), normalize_embeddings=True)

    def encode_text(self, text: str) -> np.ndarray:
        return self._model.encode(text, normalize_embeddings=True)


def get_clip_encoder(backend: str, model_name: str = "clip-ViT-B-32") -> ClipEncoder:
    if backend == "fake":
        return FakeClipEncoder()
    if backend == "clip":
        return RealClipEncoder(model_name=model_name)
    raise ValueError(f"Unknown CLIP backend: {backend}")


@dataclass
class VisualFrame:
    timestamp: float
    frame_path: str
    vector: np.ndarray


class VisualFrameIndex:
    """Holds CLIP-encoded frames for ONE video and supports text-to-image
    similarity search over them. One instance per video, same per-source
    scoping pattern as everything else in this project.
    """

    def __init__(self, encoder: ClipEncoder, min_score: Optional[float] = None):
        """min_score (added after a real gap found via live testing): the
        same relevance-floor pattern already proven in reranker.py's
        OverlapReranker/CrossEncoderReranker. Without it, search() always
        returns exactly top_k frames regardless of whether the weaker
        ones clear any meaningful bar — confirmed live: asking for
        top_k=3 when only 2 frames were genuinely relevant padded in a
        clearly unrelated third frame (score 0.254 vs. 0.296/0.299 for
        the two real matches — a real confidence drop-off, not a tie).
        Left as None by default (no filtering) since CLIP's cross-modal
        (image-text) similarity scores run in a different, lower, more
        variable numeric range than typical same-modal text similarity —
        picking a universally good default threshold needs empirical
        tuning against your own content, unlike OverlapReranker's
        min_score=1, which was straightforward to justify analytically.
        """
        self._encoder = encoder
        self._min_score = min_score
        self._frames: List[VisualFrame] = []

    def add_frame(self, timestamp: float, frame_path: str) -> None:
        vector = self._encoder.encode_image(frame_path)
        self._frames.append(VisualFrame(timestamp=timestamp, frame_path=frame_path, vector=vector))

    def __len__(self) -> int:
        return len(self._frames)

    def search(
        self, text_query: str, top_k: int = 3, min_score: Optional[float] = None
    ) -> List[Tuple[VisualFrame, float]]:
        if not self._frames:
            return []

        effective_min_score = min_score if min_score is not None else self._min_score

        query_vector = self._encoder.encode_text(text_query)
        scored = [(f, float(np.dot(query_vector, f.vector))) for f in self._frames]

        if effective_min_score is not None:
            scored = [pair for pair in scored if pair[1] >= effective_min_score]

        scored.sort(key=lambda pair: -pair[1])
        return scored[:top_k]

def build_visual_index_from_video(
    media_path: str, encoder: ClipEncoder, output_dir: str, frame_interval_seconds: float = 10.0
) -> VisualFrameIndex:
    """Extracts frames from a video via ffmpeg (same system binary this
    project already depends on for Whisper's audio extraction and
    Tesseract's frame sampling — no new system dependency) and encodes
    each one, building a searchable VisualFrameIndex.

    output_dir: where extracted frame images are saved PERSISTENTLY (NOT
    a temp directory that gets deleted) — a real bug caught before
    shipping: using tempfile.TemporaryDirectory() here would delete every
    frame the moment this function returns, leaving VisualFrame.frame_path
    pointing at files that no longer exist. The embedding vector itself
    would still work fine (it's just a NumPy array), but anyone wanting
    to actually view a matched frame later would hit a dangling path.
    Caller chooses/creates this directory (e.g. a per-tenant, per-video
    subdirectory) — same pattern as this project's existing upload
    directory handling.
    """
    index = VisualFrameIndex(encoder)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    frame_pattern = str(output_path / "frame_%05d.png")
    subprocess.run(
        ["ffmpeg", "-i", media_path, "-vf", f"fps=1/{frame_interval_seconds}", frame_pattern],
        check=True,
        capture_output=True,
    )

    frame_files = sorted(output_path.glob("frame_*.png"))
    for i, frame_path in enumerate(frame_files):
        timestamp = i * frame_interval_seconds
        index.add_frame(timestamp, str(frame_path))

    return index