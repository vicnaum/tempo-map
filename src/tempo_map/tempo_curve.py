"""A separate piecewise-constant tempo view bounded by beat timing error."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from ._validation import TIME_TOLERANCE_SECONDS, nonnegative, positive
from .result import TempoMap, TempoNode


@dataclass(frozen=True)
class SimplifiedTempoCurve:
    nodes: tuple[TempoNode, ...]
    beat_times: tuple[float, ...]
    max_timing_error_ms: float


def simplify_tempo(
    result: TempoMap,
    *,
    tolerance_ms: float,
    protected_times: Sequence[float] = (),
    step_fraction: float = 0.04,
) -> SimplifiedTempoCurve:
    """Build a compact curve without editing the original beat sequence.

    Each `protected_times` entry must align with a beat within the canonical
    timestamp tolerance. The curve anchors at that beat's exact time. Off-beat
    entries raise ValueError.
    """
    tolerance = nonnegative(tolerance_ms, "tolerance_ms") / 1000
    discontinuity = positive(step_fraction, "step_fraction")
    times = [beat.time_seconds for beat in result.beats]
    stops = set()
    for boundary in protected_times:
        time = nonnegative(boundary, "protected time")
        right = bisect_left(times, time)
        near = range(max(0, right - 1), min(len(times), right + 1))
        index = min(near, key=lambda i: abs(times[i] - time), default=None)
        if index is None or abs(times[index] - time) > TIME_TOLERANCE_SECONDS:
            raise ValueError(f"Protected time {time} seconds must align with a beat")
        stops.add(times[index])
    if len(times) < 2:
        return SimplifiedTempoCurve((), tuple(times), 0.0)

    stops.update(beat.time_seconds for beat in result.beats if beat.source == "hint")
    stops.update(change.time_seconds for change in result.meter_changes)
    segments = result.metadata.get("path_segments")
    if isinstance(segments, (list, tuple)):
        for segment in segments:
            if isinstance(segment, Mapping):
                stops.update(
                    segment[key]
                    for key in ("start", "end")
                    if isinstance(segment.get(key), (int, float))
                )
    periods = [b - a for a, b in pairwise(times)]
    protected = {0, len(times) - 1}
    protected.update(i for i, t in enumerate(times) if t in stops)
    for i, (a, b) in enumerate(pairwise(periods), 1):
        if abs(b / a - 1) >= discontinuity:
            protected.add(i)

    nodes = []
    estimated = times.copy()
    for first, last in pairwise(sorted(protected)):
        anchor = first
        while anchor < last:
            minimum, maximum = 0.0, float("inf")
            end = anchor + 1
            for index in range(anchor + 1, last + 1):
                distance = times[index] - times[anchor]
                beats = index - anchor
                period = distance / beats
                if not minimum <= period <= maximum:
                    break
                end = index
                minimum = max(minimum, (distance - tolerance) / beats)
                maximum = min(maximum, (distance + tolerance) / beats)
            period = (times[end] - times[anchor]) / (end - anchor)
            support = min(beat.confidence for beat in result.beats[anchor : end + 1])
            nodes.append(TempoNode(times[anchor], 60 / period, support, "simplified"))
            for index in range(anchor + 1, end):
                estimated[index] = times[anchor] + (index - anchor) * period
            anchor = end
    error = 1000 * max(abs(a - b) for a, b in zip(times, estimated, strict=True))
    return SimplifiedTempoCurve(tuple(nodes), tuple(estimated), error)
