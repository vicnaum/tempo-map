import numpy as np
import pytest
import soundfile as sf

from tempo_map.decoders.adaptive import AdaptiveDecoder
from tempo_map.decoders.structured import StructuredDecoder
from tempo_map.exporters.click_export import render_click
from tempo_map.exporters.midi_export import export_midi
from tempo_map.observations import RhythmObservations
from tempo_map.result import BeatEvent, MeterChange, TempoMap
from tempo_map.tempo_curve import simplify_tempo


def _result(times, *, duration, denominator=4, hint_index=None):
    beats = tuple(
        BeatEvent(t, None, i % 4 + 1, i % 4 == 0, 0.9, "hint" if i == hint_index else "observed")
        for i, t in enumerate(times)
    )
    return TempoMap(duration, beats=beats, meter_changes=(MeterChange(times[0], 4, denominator),))


def test_click_round_trip_uses_nearest_sample_even_at_audio_endpoint(tmp_path):
    times = [0.010075, 0.3500375, 0.7]
    result = _result(times, duration=0.7)
    output = tmp_path / "click.wav"
    render_click(result, output, sample_rate=8000)
    samples, sr = sf.read(output)
    assert sr == 8000
    starts = [int(round(time * sr)) for time in times]
    assert all(abs(samples[index]) >= 0.4 for index in starts)
    assert all(abs(samples[index - 1]) < 0.01 for index in starts)
    assert samples[starts[0]] > samples[starts[1]]


def test_midi_round_trip_preserves_pickup_tempo_phase_and_eighth_meter(tmp_path):
    mido = pytest.importorskip("mido")
    times = [0.21234, 0.72343, 1.18345, 1.57897, 2.1122, 2.59012, 21.12345]
    output = tmp_path / "song.mid"
    export_midi(_result(times, duration=22, denominator=8), output, include_clicks=True)
    file = mido.MidiFile(output)
    now = 0.0
    observed = []
    meter = []
    for msg in file:
        now += msg.time
        if msg.type == "note_on" and msg.velocity:
            observed.append((now, msg.note))
        if msg.type == "time_signature":
            meter.append((msg.numerator, msg.denominator))
    assert [time for time, _ in observed] == pytest.approx(times, abs=0.00055)
    assert observed[0][1] == observed[4][1] != observed[1][1]
    assert meter == [(4, 8)]


def test_long_midi_interval_preserves_bar_phase(tmp_path):
    mido = pytest.importorskip("mido")
    times = [*np.arange(8) / 2, *(25.5 + np.arange(8) / 2)]
    output = tmp_path / "long-gap.mid"
    export_midi(_result(times, duration=30), output, include_clicks=True)
    midi = mido.MidiFile(output)
    tick = 0
    for msg in midi.tracks[1]:
        tick += msg.time
        if msg.type == "note_on" and msg.note == 76:
            assert tick % (4 * midi.ticks_per_beat) == 0

    time = 0.0
    click_times = []
    for msg in midi:
        time += msg.time
        if msg.type == "note_on":
            click_times.append(time)
    assert click_times == pytest.approx(times, abs=1e-6)


def test_simplified_curve_bounds_every_beat_and_keeps_hint_and_step():
    times = [0.0, 0.5004, 1.0, 1.5004, 2.0, 2.6, 3.2, 3.8, 4.4]
    result = _result(times, duration=5, hint_index=2)
    curve = simplify_tempo(result, tolerance_ms=2)
    assert [node.time_seconds for node in curve.nodes] == [0, 1, 2]
    assert len(curve.nodes) < len(times) - 1
    assert curve.max_timing_error_ms <= 2
    assert np.max(np.abs(np.asarray(curve.beat_times) - times)) <= 0.002
    assert curve.beat_times[2] == 1


def test_tempo_only_midi_keeps_the_last_beat_in_the_file(tmp_path):
    mido = pytest.importorskip("mido")
    output = tmp_path / "tempo.mid"
    result = _result([0.25, 0.75, 1.25], duration=1.5)
    export_midi(result, output)

    exported = mido.MidiFile(output)
    assert exported.length == pytest.approx(1.25, abs=0.00055)
    assert all(message.type != "note_on" for track in exported.tracks for message in track)


def test_tempo_only_midi_aligns_first_beat_to_a_quarter_without_inferred_meter(tmp_path):
    mido = pytest.importorskip("mido")
    output = tmp_path / "pickup.mid"
    beats = _result([0.25, 0.75, 1.25], duration=1.5).beats
    export_midi(TempoMap(1.5, beats=beats), output)
    midi = mido.MidiFile(output)
    at = 0
    tempos = []
    for message in midi.tracks[0]:
        at += message.time
        if message.type == "set_tempo":
            tempos.append((at, message.tempo))

    assert tempos[:2] == [(0, 250_000), (midi.ticks_per_beat, 500_000)]
    assert midi.length == pytest.approx(1.25, abs=1e-6)


@pytest.mark.parametrize("decoder", [StructuredDecoder, AdaptiveDecoder])
@pytest.mark.parametrize("section", ["pickup", "after-gap", "pickup-after-gap", "complete-bar"])
def test_structured_midi_anchors_bars_at_detected_downbeats(tmp_path, decoder, section):
    mido = pytest.importorskip("mido")
    if section == "pickup":
        beats = np.arange(26) / 2
        downbeats = beats[2::4]
        anchors = [(1.0, 4)]
    elif section == "after-gap":
        first = np.arange(14) / 2
        second = 10.5 + np.arange(16) / 2
        beats = np.r_[first, second]
        downbeats = np.r_[first[::4], second[::4]]
        anchors = [(0.0, 4), (6.0, 2), (10.5, 4)]
    elif section == "pickup-after-gap":
        first = np.arange(14) / 2
        second = 10 + np.arange(17) / 2
        beats = np.r_[first, second]
        downbeats = np.r_[first[::4], second[1::4]]
        anchors = [(0.0, 4), (6.0, 3), (10.5, 4)]
    else:
        first = np.arange(16) / 2
        second = 10 + np.arange(17) / 2
        beats = np.r_[first, second]
        downbeats = np.r_[first[::4], second[1::4]]
        anchors = [(0.0, 4), (10.0, 1), (10.5, 4)]
    observations = RhythmObservations(
        100,
        0,
        beats[-1] + 1,
        "test",
        "events",
        event_beats_seconds=beats,
        event_downbeats_seconds=downbeats,
    )
    result = decoder().decode(observations)
    output = tmp_path / "structured.mid"
    export_midi(result, output, include_clicks=True)
    midi = mido.MidiFile(output)
    tick = anchor = seen_downbeats = 0
    bar_size = 4 * midi.ticks_per_beat
    for msg in mido.merge_tracks(midi.tracks):
        tick += msg.time
        if msg.type == "time_signature":
            assert msg.denominator == 4
            if section != "pickup":
                assert (tick - anchor) % bar_size == 0
            anchor = tick
            bar_size = msg.numerator * midi.ticks_per_beat
        if msg.type == "note_on" and msg.note == 76:
            assert (tick - anchor) % bar_size == 0
            seen_downbeats += 1
    assert seen_downbeats == len(downbeats)
    assert [
        (change.time_seconds, change.beats_per_bar) for change in result.meter_changes
    ] == anchors

    time = 0.0
    midi_downbeats = []
    for msg in midi:
        time += msg.time
        if msg.type == "note_on" and msg.note == 76:
            midi_downbeats.append(time)
    assert midi_downbeats == pytest.approx(downbeats, abs=1e-6)
