"""Canonical editable tempo-map types and timeline invariants."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Literal

from ._validation import (
    TIME_TOLERANCE_SECONDS,
    JSONValue,
    confidence,
    freeze_mapping,
    integer,
    nonnegative,
    positive,
    text,
)

BeatSource = Literal["observed", "inferred", "hint", "extrapolated"]


@dataclass(frozen=True)
class BeatEvent:
    time_seconds: float
    bpm_to_next: float | None
    beat_in_bar: int | None
    is_downbeat: bool
    confidence: float
    source: BeatSource

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_seconds", nonnegative(self.time_seconds, "beat time"))
        object.__setattr__(self, "confidence", confidence(self.confidence))
        if self.bpm_to_next is not None:
            object.__setattr__(self, "bpm_to_next", positive(self.bpm_to_next, "beat BPM"))
        if not isinstance(self.is_downbeat, bool):
            raise ValueError("is_downbeat must be a boolean")
        if self.beat_in_bar is not None:
            position = integer(self.beat_in_bar, "beat_in_bar", minimum=1)
            if (position == 1) != self.is_downbeat:
                raise ValueError("beat_in_bar must be 1 exactly when the beat is a downbeat")
            object.__setattr__(self, "beat_in_bar", position)
        if self.source not in ("observed", "inferred", "hint", "extrapolated"):
            raise ValueError(f"Unknown beat source {self.source!r}")


@dataclass(frozen=True)
class TempoNode:
    time_seconds: float
    bpm: float
    confidence: float
    source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_seconds", nonnegative(self.time_seconds, "tempo node time"))
        object.__setattr__(self, "bpm", positive(self.bpm, "tempo node BPM"))
        object.__setattr__(self, "confidence", confidence(self.confidence))
        text(self.source, "tempo node source")


@dataclass(frozen=True)
class MeterChange:
    time_seconds: float
    beats_per_bar: int
    denominator: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "time_seconds", nonnegative(self.time_seconds, "meter change time")
        )
        object.__setattr__(
            self, "beats_per_bar", integer(self.beats_per_bar, "beats_per_bar", minimum=1)
        )
        if self.denominator is not None:
            denominator = integer(self.denominator, "meter denominator", minimum=1)
            if denominator & (denominator - 1):
                raise ValueError("meter denominator must be a power of two")
            object.__setattr__(self, "denominator", denominator)


def resolve_range(
    duration_seconds: float, start: float | None, end: float | None
) -> tuple[float, float]:
    start = 0.0 if start is None else nonnegative(start, "relevant range start")
    end = duration_seconds if end is None else nonnegative(end, "relevant range end")
    if not start <= end <= duration_seconds:
        raise ValueError("relevant range must be ordered and within the audio duration")
    return start, end


def _timeline(
    events: tuple[BeatEvent, ...] | tuple[TempoNode, ...] | tuple[MeterChange, ...],
    name: str,
    duration: float,
    expected_type: type,
) -> list[float]:
    if any(not isinstance(event, expected_type) for event in events):
        raise ValueError(f"Invalid {name} item")
    times = [event.time_seconds for event in events]
    if times and (
        times[-1] > duration or any(b - a <= TIME_TOLERANCE_SECONDS for a, b in pairwise(times))
    ):
        raise ValueError(f"{name} times must increase, be distinct, and stay within the duration")
    return times


@dataclass(frozen=True)
class TempoMap:
    duration_seconds: float
    beats: tuple[BeatEvent, ...] = ()
    tempo_nodes: tuple[TempoNode, ...] = ()
    meter_changes: tuple[MeterChange, ...] = ()
    relevant_start_seconds: float | None = None
    relevant_end_seconds: float | None = None
    warnings: tuple[str, ...] = ()
    metadata: Mapping[str, JSONValue] = field(default_factory=dict)
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    analysis: Mapping[str, JSONValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        duration = nonnegative(self.duration_seconds, "duration_seconds")
        object.__setattr__(self, "duration_seconds", duration)
        start, end = resolve_range(duration, self.relevant_start_seconds, self.relevant_end_seconds)
        if self.relevant_start_seconds is not None:
            object.__setattr__(self, "relevant_start_seconds", start)
        if self.relevant_end_seconds is not None:
            object.__setattr__(self, "relevant_end_seconds", end)

        for name in ("beats", "tempo_nodes", "meter_changes", "warnings"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)):
                raise ValueError(f"{name} must be a sequence")
            object.__setattr__(self, name, tuple(values))
        for warning in self.warnings:
            text(warning, "warning")
        beats = _timeline(self.beats, "beat", duration, BeatEvent)
        _timeline(self.tempo_nodes, "tempo node", duration, TempoNode)
        changes = _timeline(self.meter_changes, "meter change", duration, MeterChange)
        anchored = []
        prior_index = -1
        for change, seconds in zip(self.meter_changes, changes, strict=True):
            right = bisect_left(beats, seconds)
            near = range(max(0, right - 1), min(len(beats), right + 1))
            index = min(near, key=lambda i: abs(beats[i] - seconds), default=None)
            if index is None or abs(beats[index] - seconds) > TIME_TOLERANCE_SECONDS:
                raise ValueError("meter changes must occur on a beat")
            if index <= prior_index:
                raise ValueError("meter changes must occur on distinct beats")
            anchored.append(replace(change, time_seconds=beats[index]))
            prior_index = index
        object.__setattr__(self, "meter_changes", tuple(anchored))

        for name in ("audio_sample_rate", "audio_channels"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, integer(value, name, minimum=1))
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))
        object.__setattr__(self, "analysis", freeze_mapping(self.analysis))
