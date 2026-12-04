"""Evidence-led decoder for direct events or local activation peaks."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from .. import __version__
from .._validation import TIME_TOLERANCE_SECONDS, confidence, positive
from ..hints import RhythmHint
from ..observations import RhythmObservations
from ..result import BeatEvent, BeatSource, MeterChange, TempoMap, TempoNode, resolve_range
from .common import FadePolicy, hints_in_range, validate_fade_policy


@dataclass(frozen=True)
class DirectConfig:
    beat_threshold: float = 0.5
    downbeat_threshold: float = 0.5
    match_tolerance_seconds: float = 0.07

    def __post_init__(self) -> None:
        for name in ("beat_threshold", "downbeat_threshold"):
            value = confidence(getattr(self, name), name)
            if value == 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        tolerance = positive(self.match_tolerance_seconds, "match_tolerance_seconds")
        object.__setattr__(self, "match_tolerance_seconds", tolerance)


@dataclass(frozen=True)
class _Candidate:
    time: float
    confidence: float
    downbeat: bool = False
    source: BeatSource = "observed"


def _peaks(
    values: NDArray[np.float32],
    obs: RhythmObservations,
    threshold: float,
) -> list[_Candidate]:
    valid = obs.valid_frame_mask
    if valid is None:
        valid = np.ones(values.size, dtype=np.bool_)
    # Missing neighbors make an edge eligible as a peak, but cannot refine it.
    scores = np.where(valid, values, -np.inf)
    padded = np.pad(scores, 1, constant_values=-np.inf)
    indices = find_peaks(padded, height=threshold)[0] - 1
    peaks = []
    for index in indices:
        offset = 0.0
        if 0 < index < len(values) - 1 and valid[index - 1] and valid[index + 1]:
            left, center, right = map(float, values[index - 1 : index + 2])
            if center > max(left, right):
                offset = 0.5 * (left - right) / (left - 2.0 * center + right)
        time = min((int(index) + offset) / obs.frame_rate_hz, obs.duration_seconds)
        peaks.append(_Candidate(time, float(values[index])))
    return peaks


def _events(
    times: NDArray[np.float64] | None,
    probability: NDArray[np.float32] | None,
    obs: RhythmObservations,
    threshold: float,
    start: float,
    end: float,
) -> list[_Candidate]:
    events = []
    if times is not None:
        candidates = (_Candidate(float(time), 1.0) for time in times)
    elif probability is not None:
        candidates = _peaks(probability, obs, threshold)
    else:
        return events
    for candidate in candidates:
        if start <= candidate.time <= end and (
            not events or candidate.time - events[-1].time > TIME_TOLERANCE_SECONDS
        ):
            events.append(candidate)
    return events


def _nearest(times: Sequence[float], time: float, tolerance: float) -> int | None:
    right = bisect_left(times, time)
    adjacent = range(max(0, right - 1), min(len(times), right + 1))
    index = min(adjacent, key=lambda i: abs(times[i] - time), default=None)
    if index is None or abs(times[index] - time) > tolerance + 1e-12:
        return None
    return index


def _lock_matches(
    locks: Sequence[float], times: Sequence[float], tolerance: float
) -> dict[float, int]:
    # Assign exact and closest matches before a more distant lock can claim them.
    limit = tolerance + 1e-12
    edges = sorted(
        (abs(times[index] - time), time, index)
        for time in locks
        for index in range(bisect_left(times, time - limit), bisect_right(times, time + limit))
    )
    used = set()
    matched = {}
    for _, time, index in edges:
        if time not in matched and index not in used:
            matched[time] = index
            used.add(index)
    return matched


def _attach_downbeats(
    beats: list[_Candidate],
    downbeats: Sequence[_Candidate],
    tolerance: float,
    start: float,
    end: float,
) -> int:
    times = [beat.time for beat in beats]
    unmatched = 0
    for downbeat in downbeats:
        index = _nearest(times, downbeat.time, tolerance)
        if index is None:
            unmatched += start <= downbeat.time <= end
        else:
            beats[index] = replace(beats[index], downbeat=True)
    return unmatched


def _apply_hints(
    beats: list[_Candidate],
    hints: Sequence[RhythmHint],
    tolerance: float,
    start: float,
    end: float,
) -> tuple[list[_Candidate], int]:
    locked: dict[float, _Candidate] = {}
    for hint in hints:
        if hint.locked:
            previous = locked.get(hint.time_seconds)
            locked[hint.time_seconds] = _Candidate(
                hint.time_seconds,
                max(hint.strength, previous.confidence if previous else 0.0),
                hint.kind == "downbeat" or (previous is not None and previous.downbeat),
                "hint",
            )

    locked_times = list(locked)  # Hints are already sorted by the shared contract.
    if any(b - a <= TIME_TOLERANCE_SECONDS for a, b in pairwise(locked_times)):
        raise ValueError("distinct locked hint times must be more than 1e-7 seconds apart")
    times = [beat.time for beat in beats]
    matches = _lock_matches(locked_times, times, tolerance)
    for time, index in matches.items():
        hint, matched = locked[time], beats[index]
        locked[time] = replace(
            hint,
            confidence=max(hint.confidence, matched.confidence),
            downbeat=hint.downbeat or matched.downbeat,
        )

    # Retain exact locks even when they collide numerically with a second
    # observation next to the observation already consumed by a lock.
    claimed = set(matches.values())
    beats = [
        beat
        for index, beat in enumerate(beats)
        if index not in claimed
        and _nearest(locked_times, beat.time, TIME_TOLERANCE_SECONDS) is None
    ]
    beats = sorted(
        (beat for beat in [*beats, *locked.values()] if start <= beat.time <= end),
        key=lambda beat: beat.time,
    )
    times = [beat.time for beat in beats]
    unmatched = 0
    for hint in hints:
        if hint.locked:
            continue
        index = _nearest(times, hint.time_seconds, tolerance)
        if index is None:
            unmatched += 1
            continue
        beat = beats[index]
        beats[index] = replace(
            beat,
            confidence=max(beat.confidence, hint.strength),
            downbeat=beat.downbeat or hint.kind == "downbeat",
            source="hint",
        )
    return beats, unmatched


def _bar_positions(
    beats: Sequence[_Candidate],
) -> tuple[list[int | None], tuple[MeterChange, ...]]:
    positions: list[int | None] = [None] * len(beats)
    downbeat_indices = [i for i, beat in enumerate(beats) if beat.downbeat]
    for index in downbeat_indices:
        positions[index] = 1

    meter = None
    changes = []
    for left, right in pairwise(downbeat_indices):
        length = right - left
        if not 2 <= length <= 12:
            meter = None
            continue
        if length != meter:
            changes.append(MeterChange(beats[left].time, length))
        if left == downbeat_indices[0]:
            for i in range(max(0, left - length + 1), left):
                positions[i] = length + 1 - (left - i)
        for i in range(left + 1, right):
            positions[i] = i - left + 1
        meter = length
    if meter is not None:
        last_downbeat = downbeat_indices[-1]
        for i in range(last_downbeat + 1, min(len(beats), last_downbeat + meter)):
            positions[i] = i - last_downbeat + 1
    return positions, tuple(changes)


class DirectDecoder:
    name = "direct"
    fade_policies: tuple[FadePolicy, ...] = ("performance",)

    def __init__(self, config: DirectConfig | None = None) -> None:
        self.config = DirectConfig() if config is None else config

    def decode(
        self,
        observations: RhythmObservations,
        *,
        hints: Sequence[RhythmHint] = (),
        relevant_start_seconds: float | None = None,
        relevant_end_seconds: float | None = None,
        fade_policy: FadePolicy = "performance",
    ) -> TempoMap:
        validate_fade_policy(self, fade_policy)
        obs = observations
        start, end = resolve_range(
            obs.duration_seconds, relevant_start_seconds, relevant_end_seconds
        )
        hints = hints_in_range(hints, obs.duration_seconds, start, end)
        if obs.event_beats_seconds is None and obs.beat_probability is None:
            raise ValueError("direct decoding requires beat events or dense beat probabilities")

        beats = _events(
            obs.event_beats_seconds,
            obs.beat_probability,
            obs,
            self.config.beat_threshold,
            0.0,
            obs.duration_seconds,
        )
        downbeats = _events(
            obs.event_downbeats_seconds,
            obs.downbeat_probability,
            obs,
            self.config.downbeat_threshold,
            0.0,
            obs.duration_seconds,
        )
        tolerance = self.config.match_tolerance_seconds
        unmatched_downbeats = _attach_downbeats(beats, downbeats, tolerance, start, end)
        beats, unmatched_hints = _apply_hints(beats, hints, tolerance, start, end)
        positions, meter_changes = _bar_positions(beats)
        nodes = tuple(
            TempoNode(
                left.time,
                60.0 / (right.time - left.time),
                min(left.confidence, right.confidence),
                "inferred",
            )
            for left, right in pairwise(beats)
        )
        events = tuple(
            BeatEvent(
                candidate.time,
                nodes[i].bpm if i < len(nodes) else None,
                positions[i],
                candidate.downbeat,
                candidate.confidence,
                candidate.source,
            )
            for i, candidate in enumerate(beats)
        )
        warnings = []
        if not events:
            warnings.append("No beat evidence in the relevant range.")
        elif len(events) == 1:
            warnings.append("A single beat provides no tempo interval.")
        if unmatched_downbeats:
            warnings.append(f"Ignored {unmatched_downbeats} unmatched downbeat event(s).")
        if unmatched_hints:
            warnings.append(f"Ignored {unmatched_hints} unmatched unlocked hint(s).")

        return TempoMap(
            obs.duration_seconds,
            beats=events,
            tempo_nodes=nodes,
            meter_changes=meter_changes,
            relevant_start_seconds=relevant_start_seconds,
            relevant_end_seconds=relevant_end_seconds,
            warnings=tuple(warnings),
            analysis={
                "backend": obs.backend_name,
                "model": obs.model_identifier,
                "decoder": self.name,
                "fade_policy": fade_policy,
                "frame_rate_hz": obs.frame_rate_hz,
            },
            metadata={
                "package_version": __version__,
                "decoder_preset": "direct-v1",
                "decoder_config": asdict(self.config),
                "hints": [asdict(hint) for hint in hints],
                "observations": obs.metadata,
            },
        )
