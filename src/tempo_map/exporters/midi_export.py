"""Write standard MIDI tempo and meter tracks with optional click notes."""

from math import ceil
from pathlib import Path

from .._validation import TIME_TOLERANCE_SECONDS, integer
from ..result import TempoMap
from ._files import atomic_file

_DEFAULT_TEMPO = 500_000
_MAX_TEMPO = 0xFFFFFF


def _meter_unit(denominator: int, ppq: int) -> int:
    unit, remainder = divmod(4 * ppq, denominator)
    if remainder or not unit:
        raise ValueError(f"{ppq} PPQ cannot represent the meter denominator {denominator}")
    return unit


def export_midi(
    result: TempoMap,
    path: str | Path,
    *,
    ppq: int = 960,
    include_clicks: bool = False,
    default_denominator: int = 4,
) -> None:
    """Follow exact beat times and place inferred meters on their anchoring beats."""
    try:
        import mido
    except ImportError as exc:
        raise RuntimeError("MIDI export requires tempo-map[midi]") from exc

    ppq = integer(ppq, "ppq", minimum=24)
    if ppq > 32767:
        raise ValueError("MIDI PPQ must be at most 32767")
    default_denominator = integer(default_denominator, "default_denominator", minimum=1)
    if default_denominator & (default_denominator - 1):
        raise ValueError("MIDI meter denominator must be a power of two")

    midi = mido.MidiFile(type=1, ticks_per_beat=ppq)
    tempo = midi.add_track("Tempo map")
    elapsed_us = round(result.beats[0].time_seconds * 1_000_000) if result.beats else 0
    tick = 0
    changes = {0: mido.MetaMessage("set_tempo", tempo=_DEFAULT_TEMPO)}
    if elapsed_us:
        # Use full quarters for the unvoiced pickup. Splitting the remainder
        # across lead-in quarters retains the first beat to the microsecond.
        quarters = max(1, round(elapsed_us / _DEFAULT_TEMPO))
        lead_tempo, faster_quarters = divmod(elapsed_us, quarters)
        changes[0] = mido.MetaMessage("set_tempo", tempo=lead_tempo + bool(faster_quarters))
        if faster_quarters:
            changes[faster_quarters * ppq] = mido.MetaMessage("set_tempo", tempo=lead_tempo)
        tick = quarters * ppq
    meter_events = []
    ticks = []
    meter_index = 0
    unit = ppq
    beats_per_bar = 4
    for index, beat in enumerate(result.beats):
        ticks.append(tick)
        if meter_index < len(result.meter_changes):
            meter = result.meter_changes[meter_index]
            if abs(meter.time_seconds - beat.time_seconds) <= TIME_TOLERANCE_SECONDS:
                denominator = meter.denominator or default_denominator
                unit = _meter_unit(denominator, ppq)
                beats_per_bar = meter.beats_per_bar
                meter_events.append(
                    (
                        tick,
                        mido.MetaMessage(
                            "time_signature",
                            numerator=meter.beats_per_bar,
                            denominator=denominator,
                        ),
                    )
                )
                meter_index += 1
        if index + 1 == len(result.beats):
            break

        remaining_us = result.beats[index + 1].time_seconds * 1_000_000 - elapsed_us
        # Add whole silent bars if one beat would exceed MIDI's 24-bit tempo.
        # This keeps the next beat's bar position and absolute time.
        minimum_units = max(1, ceil(remaining_us * ppq / (_MAX_TEMPO * unit)))
        units = minimum_units + (1 - minimum_units) % beats_per_bar
        interval_ticks = unit * units
        value = round(remaining_us * ppq / interval_ticks)
        if not 1 <= value <= _MAX_TEMPO:
            raise ValueError("Beat interval is outside the MIDI tempo resolution")
        changes[tick] = mido.MetaMessage("set_tempo", tempo=value)
        tick += interval_ticks
        elapsed_us += value * interval_ticks / ppq

    last = 0
    for tick, message in sorted([*changes.items(), *meter_events], key=lambda item: item[0]):
        tempo.append(message.copy(time=tick - last))
        last = tick
    if ticks:
        tempo.append(mido.MetaMessage("end_of_track", time=ticks[-1] - last))

    if include_clicks:
        track = midi.add_track("Beat and downbeat clicks")
        last = 0
        for index, (beat, at) in enumerate(zip(result.beats, ticks, strict=True)):
            note = 76 if beat.is_downbeat else 77
            length = max(1, ppq // 24)
            if index + 1 < len(ticks):
                length = min(length, ticks[index + 1] - at)
            track.append(
                mido.Message(
                    "note_on",
                    channel=9,
                    note=note,
                    velocity=110 if beat.is_downbeat else 75,
                    time=at - last,
                )
            )
            track.append(mido.Message("note_off", channel=9, note=note, time=length))
            last = at + length

    with atomic_file(path) as file:
        midi.save(file=file)
