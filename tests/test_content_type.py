from distriquery.content_type import is_document_file, is_supported_file, is_video_file


def test_video_extensions_detected():
    for name in ["clip.mp4", "clip.mov", "clip.mkv", "clip.avi", "clip.webm", "clip.mp3", "clip.wav", "clip.m4a"]:
        assert is_video_file(name) is True
        assert is_document_file(name) is False


def test_document_extensions_detected():
    for name in ["doc.txt", "doc.md", "doc.pdf", "doc.docx"]:
        assert is_document_file(name) is True
        assert is_video_file(name) is False


def test_detection_is_case_insensitive():
    assert is_video_file("LECTURE.MP4") is True
    assert is_document_file("REPORT.DOCX") is True


def test_detection_works_on_full_windows_style_paths():
    assert is_document_file(r"uploads\2\Neso Academy.docx") is True
    assert is_video_file(r"uploads\1\videoplayback.mp4") is True


def test_unsupported_extension_is_neither():
    assert is_video_file("malware.exe") is False
    assert is_document_file("malware.exe") is False
    assert is_supported_file("malware.exe") is False


def test_no_extension_is_unsupported():
    assert is_supported_file("no_extension_at_all") is False


def test_is_supported_file_covers_both_categories():
    assert is_supported_file("doc.txt") is True
    assert is_supported_file("clip.mp4") is True