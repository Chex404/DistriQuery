from distriquery.video.transcriber import FakeTranscriber, get_transcriber
import pytest


def test_fake_transcriber_splits_into_sentences():
    transcriber = FakeTranscriber(script="First sentence. Second sentence. Third sentence.")
    transcript = transcriber.transcribe("irrelevant_path.mp4")

    assert len(transcript.segments) == 3
    assert transcript.segments[0].text == "First sentence."
    assert transcript.segments[1].text == "Second sentence."
    assert transcript.segments[2].text == "Third sentence."


def test_fake_transcriber_timestamps_are_sequential_and_nonoverlapping():
    transcriber = FakeTranscriber(script="One. Two. Three.")
    transcript = transcriber.transcribe("x.mp4")

    for i in range(len(transcript.segments) - 1):
        assert transcript.segments[i].end_time <= transcript.segments[i + 1].start_time


def test_fake_transcriber_is_deterministic():
    script = "Same script every time. Produces the same output."
    t1 = FakeTranscriber(script=script).transcribe("a.mp4")
    t2 = FakeTranscriber(script=script).transcribe("b.mp4")  # different path, same script

    assert [s.text for s in t1.segments] == [s.text for s in t2.segments]
    assert [s.start_time for s in t1.segments] == [s.start_time for s in t2.segments]


def test_transcript_duration_matches_last_segment_end_time():
    transcriber = FakeTranscriber(script="A sentence. Another sentence.")
    transcript = transcriber.transcribe("x.mp4")

    assert transcript.duration == transcript.segments[-1].end_time


def test_empty_script_produces_empty_transcript():
    transcriber = FakeTranscriber(script="")
    transcript = transcriber.transcribe("x.mp4")

    assert transcript.segments == []
    assert transcript.duration == 0.0


def test_get_transcriber_factory_fake():
    transcriber = get_transcriber("fake", script="test")
    assert isinstance(transcriber, FakeTranscriber)


def test_get_transcriber_factory_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_transcriber("not-a-real-backend")

def test_get_transcriber_factory_fake_backend_ignores_model_size():
    transcriber = get_transcriber("fake", model_size="base")  # must not raise

    transcript = transcriber.transcribe("any_path.mp4")
    assert len(transcript.segments) > 0


def test_get_transcriber_factory_fake_backend_uses_sensible_default_script():
    transcriber = get_transcriber("fake")  # no script given at all

    transcript = transcriber.transcribe("any_path.mp4")
    assert len(transcript.segments) > 0