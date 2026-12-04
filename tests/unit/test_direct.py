import numpy as np
import pytest

from tempo_map.analysis import analyze
from tempo_map.audio import AudioBuffer
from tempo_map.decoders.direct import DirectDecoder
from tempo_map.hints import RhythmHint
from tempo_map.models.fake import FakeDenseModel, FakeEventModel
from tempo_map.observations import RhythmObservations


def test_event_decoder_preserves_pickup_meter_change_and_interval_tempos():
    times = (0.25, 0.75, 1.25, 1.75, 2.25, 3.0, 3.5, 4.0, 4.5, 5.0)
    audio = AudioBuffer(np.ones(800), 100)
    result = analyze(audio, model=FakeEventModel(times, [0.75, 2.25, 4.5]))

    assert [event.time_seconds for event in result.beats] == list(times)
    assert [event.beat_in_bar for event in result.beats] == [3, 1, 2, 3, 1, 2, 3, 4, 1, 2]
    assert [
        (change.time_seconds, change.beats_per_bar, change.denominator)
        for change in result.meter_changes
    ] == [(0.75, 3, None), (2.25, 4, None)]
    assert [event.source for event in result.beats] == ["observed"] * 10
    assert result.beats[-1].bpm_to_next is None
    assert result.tempo_nodes[4].bpm == 80.0
    assert len(result.tempo_nodes) == len(times) - 1
    assert result.analysis["fade_policy"] == "performance"


def test_dense_decoder_masks_invalid_frames_and_refines_valid_peaks():
    audio = AudioBuffer(np.ones(600), 100)
    model = FakeDenseModel(
        [0.7, 0.0, 0.6, 1.0, 0.8, 0.0, 0.9, 1.0],
        downbeat_probability=[0.8, 0.0, 0.0, 0.7, 0.0, 0.0, 0.9, 1.0],
        frame_rate_hz=10,
        valid_frame_mask=[True, True, True, True, True, True, True, False],
    )
    result = analyze(audio, model=model, decoder=DirectDecoder())

    assert [event.time_seconds for event in result.beats] == pytest.approx([0.0, 0.31666667, 0.6])
    assert [event.is_downbeat for event in result.beats] == [True, True, True]
    assert result.beats[0].confidence == pytest.approx(0.7)


def test_event_stream_takes_precedence_and_ignores_unmatched_downbeats():
    obs = RhythmObservations(
        frame_rate_hz=10.0,
        frame_count=4,
        duration_seconds=1.0,
        backend_name="both",
        model_identifier="synthetic",
        beat_probability=[0.0, 1.0, 0.0, 0.0],
        event_beats_seconds=[0.5, 0.5],
        event_downbeats_seconds=[0.9],
    )
    result = DirectDecoder().decode(obs)

    assert [event.time_seconds for event in result.beats] == [0.5]
    assert not result.beats[0].is_downbeat
    assert any("unmatched" in warning for warning in result.warnings)
    assert result.tempo_nodes == ()


def test_empty_event_stream_takes_precedence_over_dense_stream():
    obs = RhythmObservations(
        frame_rate_hz=10.0,
        frame_count=1,
        duration_seconds=1.0,
        backend_name="both",
        model_identifier="synthetic",
        beat_probability=[1.0],
        event_beats_seconds=[],
    )
    assert DirectDecoder().decode(obs).beats == ()


def test_direct_hints_and_range_keep_provenance_and_exact_locked_times():
    audio = AudioBuffer(np.ones(300), 100)
    result = analyze(
        audio,
        model=FakeEventModel([0.2, 0.78, 1.5, 2.8], [0.78]),
        hints=[
            RhythmHint(0.8, "beat", locked=True),
            RhythmHint(1.48, "downbeat", strength=0.6),
            RhythmHint(2.0, "beat", locked=True),
        ],
        relevant_start_seconds=0.5,
        relevant_end_seconds=2.5,
    )

    assert [event.time_seconds for event in result.beats] == [0.8, 1.5, 2.0]
    assert [event.source for event in result.beats] == ["hint", "hint", "hint"]
    assert [event.is_downbeat for event in result.beats] == [True, True, False]


def test_two_close_locked_hints_remain_distinct():
    audio = AudioBuffer(np.ones(100), 100)
    result = analyze(
        audio,
        model=FakeEventModel([0.5]),
        hints=[RhythmHint(0.48, "beat", locked=True), RhythmHint(0.52, "beat", locked=True)],
    )
    assert [event.time_seconds for event in result.beats] == [0.48, 0.52]


def test_direct_requires_beat_evidence_and_disallows_grid_policy():
    obs = RhythmObservations(10.0, 0, 1.0, "fake", "empty")
    with pytest.raises(ValueError, match="beat events or dense beat"):
        DirectDecoder().decode(obs)
    obs = FakeEventModel([]).analyze(AudioBuffer(np.ones(100), 100))
    with pytest.raises(ValueError, match="fade policy"):
        DirectDecoder().decode(obs, fade_policy="grid")


def test_range_keeps_downbeat_association_at_first_retained_beat():
    result = analyze(
        AudioBuffer(np.ones(300), 100),
        model=FakeEventModel([0.5, 1, 1.5, 2, 2.5], [0.48, 2.5]),
        relevant_start_seconds=0.5,
    )
    assert result.beats[0].is_downbeat
    assert [change.beats_per_bar for change in result.meter_changes] == [4]


def test_exact_lock_keeps_its_downbeat_before_nearby_locks_claim_observations():
    result = analyze(
        AudioBuffer(np.ones(150), 100),
        model=FakeEventModel([0.5, 0.55, 1], [0.5]),
        hints=[RhythmHint(0.45, "beat", locked=True), RhythmHint(0.5, "beat", locked=True)],
    )
    assert [beat.time_seconds for beat in result.beats] == [0.45, 0.5, 0.55, 1]
    assert [beat.time_seconds for beat in result.beats if beat.is_downbeat] == [0.5]


def test_hint_match_accepts_exact_tolerance_with_float_roundoff():
    result = analyze(
        AudioBuffer(np.ones(150), 100),
        model=FakeEventModel([0.64, 1]),
        hints=[RhythmHint(0.57, "beat", locked=True)],
    )
    assert [beat.time_seconds for beat in result.beats] == [0.57, 1]


def test_first_lock_can_retime_a_downbeat_just_outside_the_range():
    result = analyze(
        AudioBuffer(np.ones(300), 100),
        model=FakeEventModel([0.49, 1, 1.5, 2, 2.5], [0.49, 2.5]),
        relevant_start_seconds=0.5,
        hints=[RhythmHint(0.5, "beat", locked=True)],
    )
    assert result.beats[0].is_downbeat
    assert [change.beats_per_bar for change in result.meter_changes] == [4]
