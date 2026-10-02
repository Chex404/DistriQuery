import pytest

from distriquery.visual_index import FakeClipEncoder, VisualFrameIndex, get_clip_encoder


def _index():
    return VisualFrameIndex(FakeClipEncoder(dim=64))


def test_search_ranks_the_most_relevant_frame_first():
    index = _index()
    index.add_frame(0.0, "frame_whiteboard_diagram_architecture.png")
    index.add_frame(10.0, "frame_person_speaking_closeup.png")
    index.add_frame(20.0, "frame_bar_chart_graph_statistics.png")

    results = index.search("a diagram on a whiteboard", top_k=3)

    assert results[0][0].frame_path == "frame_whiteboard_diagram_architecture.png"


def test_search_respects_top_k():
    index = _index()
    for i in range(10):
        index.add_frame(float(i), f"frame_{i}.png")

    results = index.search("anything", top_k=3)

    assert len(results) == 3


def test_search_on_empty_index_returns_empty():
    index = _index()
    assert index.search("anything") == []


def test_len_reflects_number_of_frames():
    index = _index()
    assert len(index) == 0

    index.add_frame(0.0, "frame_a.png")
    index.add_frame(10.0, "frame_b.png")

    assert len(index) == 2


def test_get_clip_encoder_factory_fake():
    encoder = get_clip_encoder("fake")
    assert isinstance(encoder, FakeClipEncoder)


def test_get_clip_encoder_factory_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_clip_encoder("not-a-real-backend")


def test_min_score_excludes_padded_irrelevant_frames():
    """Regression test for a real gap found via live testing: without a
    floor, search() always returns exactly top_k frames, padding in
    clearly irrelevant ones to fill the count - confirmed live, a
    genuinely unrelated frame got returned alongside two real matches
    purely to satisfy top_k=3.
    """
    index = _index()
    index.add_frame(0.0, "frame_whiteboard_diagram_architecture.png")
    index.add_frame(10.0, "frame_person_speaking_closeup.png")
    index.add_frame(20.0, "frame_bar_chart_graph_statistics.png")

    without_floor = index.search("a diagram on a whiteboard", top_k=3)
    with_floor = index.search("a diagram on a whiteboard", top_k=3, min_score=0.1)

    assert len(without_floor) == 3  # the bug, reproduced
    assert len(with_floor) == 1  # the fix
    assert with_floor[0][0].frame_path == "frame_whiteboard_diagram_architecture.png"


def test_instance_level_min_score_applies_when_no_per_call_override_given():
    index = VisualFrameIndex(FakeClipEncoder(dim=64), min_score=0.1)
    index.add_frame(0.0, "frame_whiteboard_diagram_architecture.png")
    index.add_frame(10.0, "frame_person_speaking_closeup.png")

    results = index.search("a diagram on a whiteboard", top_k=2)

    assert len(results) == 1


def test_per_call_min_score_overrides_instance_level_default():
    index = VisualFrameIndex(FakeClipEncoder(dim=64), min_score=0.9)  # very strict instance default
    index.add_frame(0.0, "frame_whiteboard_diagram_architecture.png")

    results = index.search("a diagram on a whiteboard", top_k=1, min_score=0.0)  # loosen for this call

    assert len(results) == 1


def test_frames_carry_correct_timestamps():
    index = _index()
    index.add_frame(0.0, "a.png")
    index.add_frame(15.5, "b.png")

    results = index.search("a.png", top_k=2)  # fake encoder uses the path itself
    timestamps = {frame.timestamp for frame, _ in results}

    assert timestamps == {0.0, 15.5}