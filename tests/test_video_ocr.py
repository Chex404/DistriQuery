import pytest

from distriquery.video.ocr import FakeOCR, get_ocr_extractor


def test_fake_ocr_returns_configured_segments():
    ocr = FakeOCR(segments={5.0: "slide text here", 20.0: "second slide"})

    segments = ocr.extract("any_path.mp4")

    assert len(segments) == 2
    assert segments[0].text == "slide text here"
    assert segments[1].text == "second slide"


def test_fake_ocr_segments_are_sorted_by_time():
    ocr = FakeOCR(segments={20.0: "later", 5.0: "earlier"})

    segments = ocr.extract("any_path.mp4")

    assert [s.text for s in segments] == ["earlier", "later"]


def test_fake_ocr_with_no_segments_returns_empty():
    ocr = FakeOCR()

    assert ocr.extract("any_path.mp4") == []


def test_fake_ocr_segment_covers_a_time_window_around_the_given_time():
    ocr = FakeOCR(segments={10.0: "text"}, window=4.0)

    segments = ocr.extract("any_path.mp4")

    assert segments[0].start_time == 10.0
    assert segments[0].end_time == 14.0


def test_get_ocr_extractor_factory_fake():
    extractor = get_ocr_extractor("fake", fake_segments={1.0: "x"})
    assert isinstance(extractor, FakeOCR)

    segments = extractor.extract("any_path.mp4")
    assert len(segments) == 1


def test_get_ocr_extractor_factory_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_ocr_extractor("not-a-real-backend")


def test_get_ocr_extractor_factory_fake_ignores_irrelevant_tesseract_args():
    """Regression-style test for the same bug class already found twice
    in this project (get_transcriber's model_size, get_llm_client's
    model) — confirms the fake backend doesn't choke on an argument that
    only makes sense for the real backend.
    """
    extractor = get_ocr_extractor("fake", frame_interval_seconds=10.0)  # must not raise
    assert isinstance(extractor, FakeOCR)