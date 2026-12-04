from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from tempo_map.audio import AudioBuffer, load_audio
from tempo_map.capabilities import ModelCapability
from tempo_map.hints import RhythmHint
from tempo_map.observations import RhythmObservations
from tempo_map.result import BeatEvent, MeterChange, TempoMap, TempoNode


def test_audio_file_preserves_channels_and_can_prepare_mono_pcm(tmp_path):
    path = tmp_path / "input.wav"
    samples = np.tile([0.75, -0.25], (800, 1))
    sf.write(path, samples, 8000, subtype="FLOAT")
    audio = load_audio(path)

    assert audio.samples.shape == (800, 2)
    assert audio.duration_seconds == 0.1
    assert audio.sample_rate == 8000
    assert audio.mono().samples[0, 0] == 0.25
    assert audio.mono().resample(16000).samples.shape == (1600, 1)


@pytest.mark.parametrize("samples", [np.array([np.nan]), np.zeros((2, 0)), [1j]])
def test_audio_rejects_malformed_pcm(samples):
    with pytest.raises(ValueError):
        AudioBuffer(samples, 44100)


def observations(**changes):
    values = dict(
        frame_rate_hz=4.0,
        frame_count=4,
        duration_seconds=1.0,
        backend_name="example",
        model_identifier="sample",
    )
    return RhythmObservations(**(values | changes))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"beat_probability": [0.0, 0.8]}, "beat_probability"),
        ({"beat_probability": [0.0, 1.00000000001, 0.0, 0.0]}, "beat_probability"),
        ({"downbeat_probability": [0.0, np.nan, 0.0, 0.0]}, "downbeat_probability"),
        ({"valid_frame_mask": [1, 0, 1, 1]}, "valid_frame_mask"),
        ({"frame_count": 8, "beat_probability": np.zeros(8)}, "duration"),
        ({"tempo_probability": np.zeros((4, 2))}, "tempo_values_bpm"),
        ({"meter_probability": np.zeros((4, 2)), "meter_values": [0.0, 4.5]}, "meter_values"),
        ({"event_beats_seconds": [0.7, 0.6]}, "event_beats_seconds"),
        ({"event_downbeats_seconds": [1.01]}, "event_downbeats_seconds"),
    ],
)
def test_observations_reject_malformed_streams(changes, message):
    with pytest.raises(ValueError, match=message):
        observations(**changes)


def test_observations_own_their_inputs_and_report_optional_streams():
    beats = np.array([0.0, 0.8, 0.0, 0.0])
    metadata = {"checkpoint": {"files": ["small"]}}
    obs = observations(
        beat_probability=beats,
        tempo_probability=[[0.0, 1.0]] * 4,
        tempo_values_bpm=[0, 120],
        event_beats_seconds=[],
        metadata=metadata,
    )
    beats[:] = 0.0
    metadata["checkpoint"]["files"].append("large")

    assert obs.capabilities == (
        ModelCapability.BEAT_DENSE | ModelCapability.TEMPO_DENSE | ModelCapability.EVENT_BEATS
    )
    assert obs.beat_probability[1] == pytest.approx(0.8)
    assert obs.metadata["checkpoint"]["files"] == ("small",)
    with pytest.raises(ValueError):
        obs.beat_probability[1] = 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"time_seconds": float("inf")},
        {"time_seconds": -1},
        {"kind": "tempo"},
        {"strength": 0.0},
        {"locked": "yes"},
    ],
)
def test_invalid_hints_raise(changes):
    fields = dict(time_seconds=0.25, kind="beat")
    with pytest.raises(ValueError):
        RhythmHint(**(fields | changes))


def test_result_rejects_conflicting_phase_and_nonfinite_bpm():
    with pytest.raises(ValueError, match="beat_in_bar"):
        BeatEvent(0.0, 120.0, 2, True, 1.0, "observed")
    with pytest.raises(ValueError, match="BPM"):
        TempoNode(0.0, float("inf"), 1.0, "observed")


def test_result_rejects_duplicate_beats_nodes_and_offbeat_meter_changes():
    beat = BeatEvent(0.5, None, 1, True, 1.0, "observed")
    result = TempoMap(2.0, beats=(beat,))
    with pytest.raises(ValueError, match="beat"):
        replace(result, beats=(beat, replace(beat, time_seconds=0.500000001)))
    node = TempoNode(0.5, 120.0, 1.0, "observed")
    with pytest.raises(ValueError, match="tempo node"):
        replace(result, tempo_nodes=(node, node))
    with pytest.raises(ValueError, match="occur on a beat"):
        replace(result, meter_changes=(MeterChange(0.6, 4),))


def test_float32_model_timestamp_at_the_audio_endpoint_is_canonicalized():
    obs = observations(
        frame_count=0, duration_seconds=0.1, event_beats_seconds=np.array([0.1], dtype=np.float32)
    )
    assert obs.event_beats_seconds.tolist() == [0.1]


def test_meter_axis_rejects_float32_value_just_above_int32():
    with pytest.raises(ValueError, match="meter_values"):
        observations(
            meter_values=np.array([2**31], dtype=np.float32), meter_probability=np.ones((4, 1))
        )


def test_two_meter_changes_cannot_share_the_same_beat_anchor():
    beat = BeatEvent(0.5, None, 1, True, 1.0, "observed")
    with pytest.raises(ValueError, match="distinct beat"):
        TempoMap(
            2.0,
            beats=(beat,),
            meter_changes=(
                MeterChange(0.499999925, 3),
                MeterChange(0.500000075, 4),
            ),
        )
    result = TempoMap(2.0, beats=(beat,), meter_changes=(MeterChange(0.500000075, 4),))
    assert result.meter_changes == (MeterChange(0.5, 4),)


def test_float32_exact_timestamp_below_a_later_endpoint_is_preserved():
    obs = observations(
        frame_count=0,
        duration_seconds=512 + 1 / 48000,
        event_beats_seconds=np.array([512], dtype=np.float32),
    )
    assert obs.event_beats_seconds.tolist() == [512]
