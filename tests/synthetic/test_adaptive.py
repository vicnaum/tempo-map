from dataclasses import replace

import numpy as np
import pytest
from test_structured import dense_observations

from tempo_map.decoders.adaptive import AdaptiveDecoder
from tempo_map.decoders.structured import StructuredDecoder
from tempo_map.hints import RhythmHint
from tempo_map.metrics import compare_maps
from tempo_map.result import BeatEvent, TempoMap


def truth_map(times, duration):
    return TempoMap(
        duration,
        beats=tuple(
            BeatEvent(t, None, i % 4 + 1, i % 4 == 0, 1, "observed") for i, t in enumerate(times)
        ),
    )


def test_adaptive_avoids_octave_grid_with_strong_offbeats_and_supported_bars():
    times = [0.5 * i for i in range(25)]
    offbeats = [time + 0.25 for time in times[:-1]]
    obs = dense_observations(
        times, times[::4], duration=12.2, offbeats=offbeats, offbeat_strength=0.82
    )
    obs = replace(obs, tempo_probability=None, tempo_values_bpm=None)
    adaptive = AdaptiveDecoder().decode(obs)
    compatible = StructuredDecoder().decode(obs)
    truth = truth_map(times, obs.duration_seconds)
    baseline = compare_maps(truth, compatible, start=0, end=12)
    improved = compare_maps(truth, adaptive, start=0, end=12)
    assert improved["beats"]["f1"] == 1
    assert improved["beats"]["f1"] > baseline["beats"]["f1"]
    assert improved["downbeats"]["f1"] == 1


@pytest.mark.parametrize("kind", ["steady", "accelerando", "ritardando", "step", "swing"])
def test_adaptive_preserves_steady_ramped_and_stepped_timing(kind):
    if kind == "steady":
        steps = np.full(32, 0.5)
    elif kind == "accelerando":
        steps = np.linspace(0.65, 0.43, 32)
    elif kind == "ritardando":
        steps = np.linspace(0.43, 0.65, 32)
    elif kind == "swing":
        steps = np.tile([0.60, 0.44], 16)
    else:
        steps = np.r_[np.full(16, 60 / 87), np.full(16, 60 / 92)]
    times = np.r_[0.0, steps.cumsum()].round(2).tolist()
    obs = dense_observations(times, times[::4], duration=times[-1] + 0.1)
    obs = replace(obs, tempo_probability=None, tempo_values_bpm=None)
    adaptive = AdaptiveDecoder().decode(obs)
    assert [b.time_seconds for b in adaptive.beats] == times
    assert [b.time_seconds for b in adaptive.beats if b.is_downbeat] == times[::4]
    assert adaptive.metadata["path_segments"][0]["phase_confidence"][0] > 0.9


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("transition_frame", [850, 851, 901, None])
def test_sustained_supported_octave_step_preserves_both_sections(locked, transition_frame):
    times = [i / 2 for i in range(17)] + list(range(9, 17))
    obs = dense_observations(times, times[::4], duration=16.1)
    if transition_frame is None:
        obs = replace(obs, tempo_probability=None, tempo_values_bpm=None)
    else:
        tempo = np.zeros((obs.frame_count, 2), dtype=np.float32)
        tempo[:transition_frame, 0] = 1
        tempo[transition_frame:, 1] = 1
        obs = replace(obs, tempo_probability=tempo, tempo_values_bpm=np.array([120, 60]))
    hints = (
        [RhythmHint(0, "beat", locked=True), RhythmHint(16, "beat", locked=True)] if locked else []
    )
    result = AdaptiveDecoder().decode(obs, hints=hints)
    assert [beat.time_seconds for beat in result.beats] == times
