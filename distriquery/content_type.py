"""Decides whether an uploaded file is a video/audio file or a text
document, purely by extension. This is the ONE place that decision is
made — both the upload endpoint (to validate the extension) and the
ingestion worker (to decide whether to call ingest_document() or
ingest_video()) import this same function, so the two can never disagree
about what a given file is.
"""

import os

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".mp3", ".wav", ".m4a"}
DOCUMENT_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def _extension(filename: str) -> str:
    return os.path.splitext(filename)[1].lower()


def is_video_file(filename: str) -> bool:
    return _extension(filename) in VIDEO_EXTENSIONS


def is_document_file(filename: str) -> bool:
    return _extension(filename) in DOCUMENT_EXTENSIONS


def is_supported_file(filename: str) -> bool:
    return is_video_file(filename) or is_document_file(filename)