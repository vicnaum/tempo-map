from dataclasses import replace

import numpy as np
import pytest

from tempo_map.decoders.adaptive import AdaptiveDecoder
from tempo_map.decoders.structured import StructuredConfig, StructuredDecoder
from tempo_map.hints import RhythmHint
from tempo_map.observations import RhythmObservations


def dense_observations(
    times, downbeat_times, *, duration, bpm=120, meter=4, offbeats=(), offbeat_strength=0.16
):
    rate = 100
    size = int(duration * rate) + 1
    beats = np.full(size, 0.01, dtype=np.float32)
    downbeats = np.full(size, 0.02, dtype=np.float32)
    tempo = np.zeros((size, 2), dtype=np.float32)
    tempo[:, 0] = 0.97
    tempo[:, 1] = 0.03
    for time in times:
        beats[round(time * rate)] = 0.97
    for time in offbeats:
        beats[round(time * rate)] = offbeat_strength
    for time in downbeat_times:
        downbeats[round(time * rate)] = 0.96
    return RhythmObservations(
        rate,
        size,
        duration,
        "synthetic",
        "clicks",
        beat_probability=beats,
        downbeat_probability=downbeats,
        tempo_probability=tempo,
        tempo_values_bpm=np.array([bpm, 2 * bpm]),
        meter_probability=np.ones((size, 1)),
        meter_values=np.array([meter]),
    )


@pytest.mark.parametrize(("bpm", "meter"), [(60, 3), (90, 5), (120, 4), (120, 6), (180, 7)])
def test_structured_preserves_known_grid_and_bar_phase(bpm, meter):
    truth = [round(index * 60 / bpm, 2) for index in range(3 * meter + 1)]
    obs = dense_observations(truth, truth[::meter], duration=truth[-1] + 0.1, bpm=bpm, meter=meter)
    result = StructuredDecoder().decode(obs)
    assert [beat.time_seconds for beat in result.beats] == truth
    assert [beat.time_seconds for beat in result.beats if beat.is_downbeat] == truth[::meter]
    assert [change.beats_per_bar for change in result.meter_changes] == [meter]


def test_structured_fills_interior_missing_beat_from_tempo_evidence():
    truth = [0.25 + 0.5 * index for index in range(12)]
    missing = truth[6]
    obs = dense_observations(
        [time for time in truth if time != missing],
        truth[::4],
        duration=truth[-1] + 0.1,
        offbeats=[4.5],
    )
    result = StructuredDecoder().decode(obs)
    assert [beat.time_seconds for beat in result.beats] == truth
    assert result.beats[6].source == "inferred"
    assert result.beats[6].confidence < result.beats[5].confidence


def test_fade_policies_label_continuation_and_enforce_bounds():
    truth = [0.5 * index for index in range(10)]
    obs = dense_observations(truth, truth[::4], duration=8)
    decoder = StructuredDecoder()
    performance = decoder.decode(obs)
    bounded = decoder.decode(obs, fade_policy="bounded-grid")
    grid = decoder.decode(obs, fade_policy="grid", relevant_end_seconds=7.1)
    assert performance.beats[-1].time_seconds == 4.5
    assert [beat.time_seconds for beat in bounded.beats[-2:]] == [5, 5.5]
    assert [beat.source for beat in bounded.beats[-2:]] == ["extrapolated"] * 2
    assert bounded.beats[-1].confidence < bounded.beats[-2].confidence
    assert grid.beats[-1].time_seconds == 7


def test_locked_downbeat_survives_subframe_rounding():
    truth = [0.25 + 0.5 * index for index in range(12)]
    obs = dense_observations(truth, truth[::4], duration=6)
    result = StructuredDecoder().decode(obs, hints=[RhythmHint(2.253, "downbeat", locked=True)])
    assert [beat.time_seconds for beat in result.beats if beat.source == "hint"] == [2.253]
    assert result.beats[4].is_downbeat


def test_soft_downbeat_does_not_change_a_beat_lock_into_a_downbeat_lock():
    times = np.arange(1, 10) / 2
    obs = dense_observations(times, times[::4], duration=5)
    result = StructuredDecoder().decode(
        obs,
        hints=[
            RhythmHint(0.5, "downbeat", locked=True),
            RhythmHint(1.0, "beat", locked=True),
            RhythmHint(1.01, "downbeat", strength=0.3),
        ],
    )
    assert [b.time_seconds for b in result.beats] == list(times)
    assert [b.time_seconds for b in result.beats if b.is_downbeat] == list(times[::4])


def test_unknown_meter_probability_does_not_penalize_a_meter_prior():
    times = np.arange(9) / 2
    obs = dense_observations(times, [], duration=4.5)
    row = np.zeros(13)
    row[0] = 1
    obs = replace(
        obs,
        beat_probability=np.where(obs.beat_probability > 0.9, 0.42, 0.01),
        downbeat_probability=np.full(obs.frame_count, 0.5),
        meter_probability=np.tile(row, (obs.frame_count, 1)),
        meter_values=np.arange(13),
    )
    result = StructuredDecoder(StructuredConfig(meter_prior=4)).decode(obs)
    assert [b.time_seconds for b in result.beats] == list(times)


def test_adaptive_retries_when_only_the_tempo_head_blocks_the_grid():
    times = np.arange(25) / 2
    obs = dense_observations(times, times[::4], duration=12.1)
    obs = replace(
        obs,
        beat_probability=np.where(obs.beat_probability > 0.9, 0.7, 0.01),
        downbeat_probability=np.full(obs.frame_count, 0.5),
        tempo_probability=np.tile([0.0, 0.0, 1.0], (obs.frame_count, 1)),
        tempo_values_bpm=np.array([60, 120, 180]),
        meter_probability=None,
        meter_values=None,
    )
    result = AdaptiveDecoder().decode(obs)
    assert [b.time_seconds for b in result.beats] == list(times)
    assert any("beat and downbeat evidence" in warning for warning in result.warnings)


def test_incompatible_locked_hints_return_a_diagnostic_instead_of_dropping_a_lock():
    obs = dense_observations([0.25, 0.75], [], duration=1)
    result = StructuredDecoder().decode(
        obs, hints=[RhythmHint(0.24, "beat", locked=True), RhythmHint(0.29, "beat", locked=True)]
    )
    assert result.beats == ()
    assert any("no valid" in warning.lower() for warning in result.warnings)


def test_grid_snaps_a_near_zero_pickup_and_respects_the_audio_end():
    times = [0.498 + 0.5 * index for index in range(9)]
    observations = RhythmObservations(
        100,
        0,
        5,
        "test",
        "events",
        event_beats_seconds=np.asarray(times),
    )
    result = StructuredDecoder().decode(observations, fade_policy="bounded-grid")
    assert result.beats[0].time_seconds == 0
    assert result.beats[0].source == "extrapolated"
    assert result.beats[-1].time_seconds == pytest.approx(4.498)


def test_performance_resumes_after_missing_coverage_without_filling_it():
    times = [1.5 + 0.5 * i for i in range(7)] + [7 + 0.5 * i for i in range(7)]
    obs = dense_observations(times, [1.5, 3.5, 7, 9], duration=12)
    validity = np.ones(obs.frame_count, dtype=np.bool_)
    validity[451:700] = False
    result = StructuredDecoder().decode(replace(obs, valid_frame_mask=validity))
    assert [beat.time_seconds for beat in result.beats] == times
    assert all(beat.source == "observed" for beat in result.beats)


@pytest.mark.parametrize("meter_prior", [3, np.int64(3)])
def test_wrong_meter_prior_can_lose_to_repeated_event_downbeats(meter_prior):
    times = np.arange(17) * 0.5
    observations = RhythmObservations(
        100,
        0,
        8.1,
        "test",
        "events",
        event_beats_seconds=times,
        event_downbeats_seconds=times[::4],
    )
    result = StructuredDecoder(StructuredConfig(meter_prior=meter_prior)).decode(observations)
    assert [change.beats_per_bar for change in result.meter_changes] == [4]
    assert [beat.time_seconds for beat in result.beats if beat.is_downbeat] == list(times[::4])


@pytest.mark.parametrize("meter_peak", [None, 2, 8])
def test_adaptive_keeps_repeated_bars_when_meter_head_disagrees(meter_peak):
    times = np.arange(25) / 2
    obs = dense_observations(times, times[::4], duration=12.1)
    row = np.full(13, 1 / 13)
    if meter_peak is not None:
        row[:] = 0.4 / 12
        row[meter_peak] = 0.6
    rows = np.tile(row, (obs.frame_count, 1))
    obs = replace(obs, meter_probability=rows, meter_values=np.arange(13))
    result = AdaptiveDecoder().decode(obs)
    assert [beat.time_seconds for beat in result.beats] == list(times)
    assert [beat.time_seconds for beat in result.beats if beat.is_downbeat] == list(times[::4])
    assert [change.beats_per_bar for change in result.meter_changes] == [4]


@pytest.mark.parametrize("tempo_head", ["flat", "absent", "octave-error"])
def test_adaptive_recovers_beats_when_incompatible_heads_block_every_path(tempo_head):
    times = np.arange(25) / 2
    obs = dense_observations(times, times[::4], duration=12.1, meter=8)
    if tempo_head == "absent":
        obs = replace(obs, tempo_probability=None, tempo_values_bpm=None)
    else:
        row = np.full(221, 1 / 221)
        if tempo_head == "octave-error":
            row[:] = 0
            row[30] = 1  # 60 BPM on the 30–250 BPM axis.
        obs = replace(
            obs,
            tempo_probability=np.tile(row, (obs.frame_count, 1)),
            tempo_values_bpm=np.arange(30, 251),
        )
    result = AdaptiveDecoder().decode(obs)
    assert [beat.time_seconds for beat in result.beats] == list(times)
    assert [beat.time_seconds for beat in result.beats if beat.is_downbeat] == list(times[::4])
    assert any("beat and downbeat evidence" in warning for warning in result.warnings)


@pytest.mark.parametrize("kind", ["beat", "downbeat"])
def test_adaptive_recovers_a_contracted_grid_around_a_lock(kind):
    times = np.arange(59) / 2 + 0.3
    obs = dense_observations(times, times[::4], duration=30, meter=8)
    obs = replace(obs, tempo_probability=None, tempo_values_bpm=None)
    hint = RhythmHint(5.3, kind, locked=True)
    result = AdaptiveDecoder().decode(obs, hints=[hint])
    assert len(result.beats) >= 55
    assert [b.time_seconds for b in result.beats if b.source == "hint"] == [5.3]
    assert any("beat and downbeat evidence" in warning for warning in result.warnings)


def test_adaptive_recovers_a_missing_section_independently():
    first = np.arange(33) / 2 + 0.3
    second = np.arange(40) / 2 + 20
    times = np.r_[first, second]
    obs = dense_observations(times, np.r_[first[::4], second[::4]], duration=40)
    rows = np.zeros((obs.frame_count, 2))
    rows[:2000, 0] = 1
    rows[2000:, 1] = 1
    obs = replace(
        obs,
        tempo_probability=None,
        tempo_values_bpm=None,
        meter_probability=rows,
        meter_values=np.array([4, 8]),
    )
    result = AdaptiveDecoder().decode(obs)
    assert [beat.time_seconds for beat in result.beats] == pytest.approx(times, abs=1e-6)
    assert any("beat and downbeat evidence" in warning for warning in result.warnings)


@pytest.mark.parametrize("strength", [0.16, 0.38])
def test_weak_peak_does_not_hide_rhythm_resuming_after_a_gap(strength):
    times = [i / 2 for i in range(7)] + [5 + i / 2 for i in range(7)]
    obs = dense_observations(
        times, [0, 2, 5, 7], duration=8.1, offbeats=[4], offbeat_strength=strength
    )
    tempo = obs.tempo_probability.copy()
    tempo[301:500] = 0
    obs = replace(obs, tempo_probability=tempo)
    result = StructuredDecoder().decode(obs)
    assert [beat.time_seconds for beat in result.beats] == times


def test_sustained_local_meter_can_enter_the_path_after_a_longer_section():
    times = np.arange(208) / 2
    downbeats = [*times[:200:4], *times[200::7]]
    obs = dense_observations(times, downbeats, duration=104)
    meter_rows = np.zeros((obs.frame_count, 2), dtype=np.float32)
    meter_rows[:10000, 0] = 1
    meter_rows[10000:, 1] = 1
    obs = replace(obs, meter_probability=meter_rows, meter_values=np.array([4, 7]))
    result = StructuredDecoder().decode(obs)
    assert [(change.time_seconds, change.beats_per_bar) for change in result.meter_changes] == [
        (0, 4),
        (100, 7),
    ]


def test_tail_extension_uses_only_the_last_supported_section():
    times = [0, 0.5, 1, 1.5, 2, 2.5, 3, 6, 6.5, 7]
    obs = dense_observations(times, [0, 2, 6], duration=9.1)
    result = StructuredDecoder().decode(obs, fade_policy="bounded-grid")
    assert [beat.time_seconds for beat in result.beats[-2:]] == [7.5, 8]
    assert all(beat.source == "extrapolated" for beat in result.beats[-2:])
