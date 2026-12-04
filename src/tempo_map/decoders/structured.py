"""Structured, candidate-based tempo and bar-phase decoding."""

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, fields, replace
from itertools import groupby, pairwise
from math import exp, log
from statistics import median

import numpy as np

from .. import __version__
from .._validation import TIME_TOLERANCE_SECONDS, confidence, integer, positive
from ..hints import RhythmHint
from ..observations import RhythmObservations
from ..result import BeatEvent, BeatSource, MeterChange, TempoMap, TempoNode, resolve_range
from .common import FadePolicy, hints_in_range, validate_fade_policy
from .direct import _events, _lock_matches, _nearest


@dataclass(frozen=True)
class StructuredConfig:
    tempo_min_bpm: float = 45.0
    tempo_max_bpm: float = 240.0
    meter_prior: int | None = None
    peak_threshold: float = 0.075
    anchor_threshold: float = 0.37
    restart_threshold: float = 0.6
    local_meter_threshold: float = 0.45
    local_meter_min_beats: int = 3
    candidates_per_quarter_second: int = 4
    beam_width: int = 16
    beat_weight: float = 1.65
    phase_weight: float = 0.55
    tempo_weight: float = 1.35
    meter_weight: float = 0.45
    continuity_weight: float = 12.0
    max_log_period_change: float = 0.36
    inferred_penalty: float = 0.9
    skipped_peak_weight: float = 0.55
    meter_change_penalty: float = 2.8
    hint_weight: float = 2.25
    hint_match_seconds: float = 0.075
    max_missing_beats: int = 2
    virtual_period_tolerance: float = 0.15
    extrapolation_min_confidence: float = 0.48
    extrapolation_stability: float = 0.12
    extrapolation_decay: float = 0.78
    bounded_grid_seconds: float = 1.5
    bounded_grid_beats: int = 2
    extrapolation_edge_seconds: float = 0.01

    def __post_init__(self) -> None:
        for field in fields(StructuredConfig):
            value = getattr(self, field.name)
            if field.name == "meter_prior":
                if value is not None:
                    meter = integer(value, "meter_prior", minimum=2)
                    if meter > 12:
                        raise ValueError("meter_prior must be between 2 and 12")
                    object.__setattr__(self, field.name, meter)
            elif field.type is int:
                object.__setattr__(self, field.name, integer(value, field.name, minimum=1))
            else:
                object.__setattr__(self, field.name, positive(value, field.name))
        for name in (
            "peak_threshold",
            "anchor_threshold",
            "restart_threshold",
            "local_meter_threshold",
            "extrapolation_min_confidence",
            "extrapolation_decay",
        ):
            confidence(getattr(self, name), name)
        if self.tempo_min_bpm >= self.tempo_max_bpm:
            raise ValueError("minimum tempo must be below maximum tempo")


@dataclass(frozen=True, slots=True)
class _Candidate:
    time: float
    strength: float
    down: float = 0.5
    other: float = 0.5
    source: BeatSource = "observed"
    locked: bool = False
    hint_strength: float = 0.0
    downbeat_hint_strength: float = 0.0
    downbeat_locked: bool = False
    bridges_gap: bool = False


@dataclass(frozen=True, slots=True)
class _State:
    index: int
    score: float
    period: float
    meter: int
    phase: int
    previous: "_State | None"


@dataclass(frozen=True, slots=True)
class _Path:
    states: tuple[_State, ...]
    margin: float | None
    alternative_bpm: float | None
    posterior_fallback: bool = False


def _frame(obs: RhythmObservations, time: float) -> int:
    return min(obs.frame_count - 1, max(0, round(time * obs.frame_rate_hz)))


def _valid(obs: RhythmObservations, time: float) -> bool:
    return obs.valid_frame_mask is None or (
        obs.frame_count > 0 and bool(obs.valid_frame_mask[_frame(obs, time)])
    )


def _decorate(
    obs: RhythmObservations, candidate: _Candidate, downbeat_times: Sequence[float], match: float
) -> _Candidate:
    down = 0.5
    other = 0.5
    if obs.downbeat_probability is not None and obs.frame_count and _valid(obs, candidate.time):
        index = _frame(obs, candidate.time)
        down = float(obs.downbeat_probability[index])
        other = (
            1 - down
            if obs.non_downbeat_probability is None
            else float(obs.non_downbeat_probability[index])
        )
    elif obs.event_downbeats_seconds is not None:
        down = 0.97 if _nearest(downbeat_times, candidate.time, match) is not None else 0.03
        other = 1 - down
    if candidate.downbeat_hint_strength:
        down = max(down, candidate.downbeat_hint_strength)
        other = min(other, 1 - candidate.downbeat_hint_strength)
    return replace(candidate, down=down, other=other)


def _apply_hints(
    candidates: list[_Candidate],
    hints: Sequence[RhythmHint],
    tolerance: float,
) -> list[_Candidate]:
    lock_times = sorted({hint.time_seconds for hint in hints if hint.locked})
    if any(b - a <= TIME_TOLERANCE_SECONDS for a, b in pairwise(lock_times)):
        raise ValueError("Distinct locked hint times must exceed timestamp tolerance")
    matches = _lock_matches(lock_times, [candidate.time for candidate in candidates], tolerance)
    locks = {}
    for hint in (hint for hint in hints if hint.locked):
        time = hint.time_seconds
        index = matches.get(time)
        candidate = locks.get(time) or (
            candidates[index] if index is not None else _Candidate(time, hint.strength)
        )
        is_downbeat = hint.kind == "downbeat"
        locks[time] = replace(
            candidate,
            time=time,
            locked=True,
            source="hint",
            hint_strength=max(candidate.hint_strength, hint.strength),
            downbeat_locked=candidate.downbeat_locked or is_downbeat,
            downbeat_hint_strength=max(
                candidate.downbeat_hint_strength, hint.strength if is_downbeat else 0
            ),
        )
    claimed = set(matches.values())
    candidates = sorted(
        [
            *(
                candidate
                for index, candidate in enumerate(candidates)
                if index not in claimed
                and _nearest(lock_times, candidate.time, TIME_TOLERANCE_SECONDS) is None
            ),
            *locks.values(),
        ],
        key=lambda candidate: candidate.time,
    )
    for hint in (hint for hint in hints if not hint.locked):
        time = hint.time_seconds
        downbeat_strength = hint.strength if hint.kind == "downbeat" else 0
        times = [candidate.time for candidate in candidates]
        nearest = _nearest(times, time, tolerance)
        if nearest is not None:
            candidate = candidates[nearest]
            candidates[nearest] = replace(
                candidate,
                source="hint",
                hint_strength=max(candidate.hint_strength, hint.strength),
                downbeat_hint_strength=max(candidate.downbeat_hint_strength, downbeat_strength),
            )
        else:
            candidates.insert(
                bisect_left(times, time),
                _Candidate(
                    time,
                    0.25,
                    source="hint",
                    hint_strength=hint.strength,
                    downbeat_hint_strength=downbeat_strength,
                ),
            )
    return candidates


def _tempo_peaks(obs: RhythmObservations, time: float, cfg: StructuredConfig) -> list[float]:
    if obs.tempo_probability is None or not obs.frame_count or not _valid(obs, time):
        return []
    row = obs.tempo_probability[_frame(obs, time)]
    indices = np.argsort(row, kind="stable")[-4:][::-1]
    return [
        float(60 / bpm)
        for index in indices
        if cfg.tempo_min_bpm <= (bpm := float(obs.tempo_values_bpm[index])) <= cfg.tempo_max_bpm
        and row[index] >= 0.12
    ]


def _add_virtual(
    candidates: list[_Candidate],
    obs: RhythmObservations,
    cfg: StructuredConfig,
) -> list[_Candidate]:
    anchors = [c for c in candidates if c.strength >= cfg.anchor_threshold or c.locked]
    times = [candidate.time for candidate in candidates]
    additions = []
    supported = set()
    for index, (left, right) in enumerate(pairwise(anchors)):
        gap = right.time - left.time
        following = [b.time - a.time for a, b in pairwise(anchors[index + 1 : index + 4])]
        if len(following) == 2 and all(
            abs(interval - gap) <= cfg.virtual_period_tolerance * gap for interval in following
        ):
            continue
        periods = _tempo_peaks(obs, (left.time + right.time) / 2, cfg)
        if not periods and index > 0 and index + 2 < len(anchors):
            before = left.time - anchors[index - 1].time
            after = anchors[index + 2].time - right.time
            if abs(before - after) <= cfg.virtual_period_tolerance * max(before, after):
                periods = [(before + after) / 2]
        for period in periods:
            steps = round(gap / period)
            if not 2 <= steps <= cfg.max_missing_beats + 1:
                continue
            if abs(gap / steps - period) > cfg.virtual_period_tolerance * period:
                continue
            if gap / steps < 60 / cfg.tempo_max_bpm or gap / steps > 60 / cfg.tempo_min_bpm:
                continue
            for step in range(1, steps):
                time = left.time + gap * step / steps
                matching = _nearest(times, time, cfg.hint_match_seconds)
                if matching is not None:
                    supported.add(matching)
                elif _valid(obs, time):
                    additions.append(_Candidate(time, 0.24, source="inferred"))
            break
    return sorted(
        [
            *(
                replace(candidate, bridges_gap=True) if index in supported else candidate
                for index, candidate in enumerate(candidates)
            ),
            *additions,
        ],
        key=lambda candidate: candidate.time,
    )


def _segment_cuts(candidates: list[_Candidate], cfg: StructuredConfig) -> list[int]:
    limit = 60 / cfg.tempo_min_bpm + TIME_TOLERANCE_SECONDS
    return [
        0,
        *(i for i, (a, b) in enumerate(pairwise(candidates), 1) if b.time - a.time > limit),
        len(candidates),
    ]


def _weak_gap_cuts(candidates: list[_Candidate], cfg: StructuredConfig) -> list[int]:
    limit = 60 / cfg.tempo_min_bpm + TIME_TOLERANCE_SECONDS
    times = [candidate.time for candidate in candidates]
    anchors = [
        candidate.time
        for candidate in candidates
        if candidate.strength >= cfg.anchor_threshold
        or candidate.locked
        or candidate.bridges_gap
        or candidate.source == "inferred"
    ]
    return [
        bisect_left(times, (left + right) / 2)
        for left, right in pairwise(anchors)
        if right - left > limit
    ]


def _supported_run(
    candidates: list[_Candidate],
    low: int,
    high: int,
    cfg: StructuredConfig,
) -> tuple[int, int] | None:
    anchors = [i for i in range(low, high) if candidates[i].strength >= cfg.restart_threshold]
    minimum, maximum = 60 / cfg.tempo_max_bpm, 60 / cfg.tempo_min_bpm
    periods = [candidates[b].time - candidates[a].time for a, b in pairwise(anchors)]
    runs = [
        (anchors[i], anchors[i + 3] + 1)
        for i in range(len(periods) - 2)
        if minimum - TIME_TOLERANCE_SECONDS <= min(periods[i : i + 3])
        and max(periods[i : i + 3]) <= maximum + TIME_TOLERANCE_SECONDS
        and max(periods[i : i + 3]) <= (1 + cfg.virtual_period_tolerance) * min(periods[i : i + 3])
    ]
    return (runs[0][0], runs[-1][1]) if runs else None


def _candidates(
    obs: RhythmObservations,
    hints: Sequence[RhythmHint],
    start: float,
    end: float,
    cfg: StructuredConfig,
) -> list[_Candidate]:
    if obs.beat_probability is None and obs.event_beats_seconds is None:
        raise ValueError("Structured decoding requires beat events or dense beat probabilities")
    dense = obs.beat_probability is not None
    evidence = _events(
        None if dense else obs.event_beats_seconds,
        obs.beat_probability,
        obs,
        cfg.peak_threshold,
        start,
        end,
    )
    buckets: dict[int, list[_Candidate]] = {}
    for event in evidence:
        if _valid(obs, event.time):
            buckets.setdefault(int(event.time * 4), []).append(
                _Candidate(event.time, event.confidence if dense else 0.97)
            )
    candidates = sorted(
        (
            candidate
            for bucket in buckets.values()
            for candidate in sorted(bucket, key=lambda event: (-event.strength, event.time))[
                : cfg.candidates_per_quarter_second
            ]
        ),
        key=lambda event: event.time,
    )
    candidates = _apply_hints(candidates, hints, cfg.hint_match_seconds)
    candidates = _add_virtual(candidates, obs, cfg)
    downbeat_times = (
        [] if obs.event_downbeats_seconds is None else obs.event_downbeats_seconds.tolist()
    )
    return [
        _decorate(obs, candidate, downbeat_times, cfg.hint_match_seconds)
        for candidate in candidates
    ]


def _possible_meters(
    candidates: list[_Candidate],
    obs: RhythmObservations,
    cfg: StructuredConfig,
    *,
    use_posteriors: bool,
) -> tuple[int, ...]:
    meters = []
    model_meter_available = False
    if cfg.meter_prior is not None:
        meters.append(cfg.meter_prior)
    if use_posteriors and obs.meter_probability is not None and obs.frame_count:
        indices = [
            _frame(obs, candidate.time) for candidate in candidates if _valid(obs, candidate.time)
        ]
        if indices:
            rows = obs.meter_probability[np.asarray(indices)]
            support = rows.mean(axis=0)
            for index in np.argsort(support, kind="stable")[::-1]:
                meter = int(obs.meter_values[index])
                if 2 <= meter <= 12 and support[index] >= 0.04:
                    model_meter_available = True
                    if meter not in meters:
                        meters.append(meter)
                if len(meters) >= 3:
                    break
            axis = np.flatnonzero((obs.meter_values >= 2) & (obs.meter_values <= 12))
            if axis.size:
                preferred = axis[np.argmax(rows[:, axis], axis=1)]
                local = [
                    int(obs.meter_values[column]) if row[column] >= cfg.local_meter_threshold else 0
                    for row, column in zip(rows, preferred, strict=True)
                ]
                for meter, run in groupby(local):
                    if meter and sum(1 for _ in run) >= cfg.local_meter_min_beats:
                        model_meter_available = True
                        if meter not in meters:
                            meters.append(meter)
    strong = [
        candidate for candidate in candidates if candidate.strength >= 0.42 or candidate.locked
    ]
    downbeats = [(index, c.time) for index, c in enumerate(strong) if c.down >= 0.58]
    spacings: Counter[int] = Counter()
    for (first, start), (last, end) in pairwise(downbeats):
        meter = last - first
        if model_meter_available:
            # Dense offbeats can double the raw beat count. Require tempo
            # evidence before using the count to challenge the meter head.
            duration = end - start
            if not any(
                abs(period * meter - duration) <= cfg.virtual_period_tolerance * duration
                for period in _tempo_peaks(obs, end, cfg)
            ):
                continue
        spacings[meter] += 1
    for meter, count in spacings.most_common():
        if not 2 <= meter <= 12:
            continue
        if model_meter_available and (count < 3 or count * 4 < 3 * (len(downbeats) - 1)):
            continue
        if meter not in meters:
            meters.append(meter)
        if model_meter_available or len(meters) == 3:
            break
    return tuple(meters) or (0,)


def _relative(value: float, strongest: float) -> float:
    return 0.35 + 0.65 * min(value / max(strongest, 1e-5), 1.0)


class _Evidence:
    def __init__(
        self,
        obs: RhythmObservations,
        candidates: list[_Candidate],
        meters: tuple[int, ...],
        cfg: StructuredConfig,
        *,
        use_posteriors: bool,
    ) -> None:
        self.cfg = cfg
        self.candidates = candidates
        self.times = [candidate.time for candidate in candidates]
        points = [candidate.time for candidate in candidates if candidate.down >= 0.58]
        self.downbeat_points = points
        self.tempo_rows = None
        self.tempo_values = None
        if use_posteriors and obs.tempo_probability is not None and obs.frame_count:
            order = np.argsort(obs.tempo_values_bpm)
            values = obs.tempo_values_bpm[order]
            eligible = (values >= cfg.tempo_min_bpm) & (values <= cfg.tempo_max_bpm)
            if np.any(eligible):
                self.tempo_values = values[eligible]
                rows = obs.tempo_probability[
                    np.array([_frame(obs, c.time) for c in candidates])[:, None],
                    order[eligible][None, :],
                ]
                rows[[not _valid(obs, c.time) for c in candidates]] = 0.0
                self.tempo_rows = rows
                self.tempo_max = rows.max(axis=1)
        self.emissions = []
        self.meter_support = []
        meter_axis = (
            {}
            if obs.meter_values is None
            else {int(value): i for i, value in enumerate(obs.meter_values)}
        )
        for candidate in candidates:
            row = None
            if (
                use_posteriors
                and obs.meter_probability is not None
                and obs.frame_count
                and _valid(obs, candidate.time)
            ):
                row = obs.meter_probability[_frame(obs, candidate.time)]
            support = (
                {}
                if row is None
                else {meter: float(row[index]) for meter, index in meter_axis.items()}
            )
            self.meter_support.append(support)
            strongest = max((support[meter] for meter in meters if meter in support), default=0.0)
            emission = {}
            for meter in meters:
                meter_cost = 0.0
                if strongest >= 1e-5 and meter in support:
                    meter_cost = cfg.meter_weight * log(_relative(support[meter], strongest))
                prior = 0.08 if cfg.meter_prior is not None and meter == cfg.meter_prior else 0.0
                base = (
                    -cfg.inferred_penalty
                    if candidate.source == "inferred"
                    else (cfg.beat_weight * log(max(candidate.strength, 1e-5) / 0.34))
                )
                base += cfg.hint_weight * candidate.hint_strength + meter_cost + prior
                for phase in range(1, meter + 1) if meter else (0,):
                    if candidate.downbeat_locked and meter and phase != 1:
                        continue
                    probability = candidate.down if phase == 1 else candidate.other
                    phase_score = (
                        cfg.phase_weight * log(max(probability, 0.025) / 0.5) if meter else 0.0
                    )
                    emission[meter, phase] = base + phase_score
            self.emissions.append(emission)

    def tempo_score(self, index: int, period: float) -> float:
        if self.tempo_rows is None or self.tempo_max[index] < 1e-5:
            return 0.0
        bpm = 60 / period
        tolerance = max(3.0, bpm * 0.035)
        left = bisect_left(self.tempo_values, bpm - tolerance)
        right = bisect_right(self.tempo_values, bpm + tolerance)
        support = float(self.tempo_rows[index, left:right].max(initial=0.0))
        return self.cfg.tempo_weight * log(_relative(support, self.tempo_max[index]))

    def tempo_confidence(self, index: int) -> float | None:
        if self.tempo_rows is None or self.tempo_max[index] < 1e-5:
            return None
        row = self.tempo_rows[index]
        if len(row) == 1:
            return float(row[0])
        distribution = row[row > 0].astype(np.float64) / float(row.sum())
        return float(np.clip(1 + np.sum(distribution * np.log(distribution)) / log(len(row)), 0, 1))

    def local_bar_length(self, index: int) -> float | None:
        points = self.downbeat_points
        if len(points) < 3:
            return None
        middle = bisect_right(points, self.candidates[index].time)
        neighbors = points[max(0, min(middle - 2, len(points) - 3)) : middle + 2]
        lengths = [right - left for left, right in pairwise(neighbors)]
        if len(lengths) < 2:
            return None
        typical = median(lengths)
        if max(abs(length - typical) for length in lengths) > 0.3 * typical:
            return None
        return typical


def _path_better(states: dict, candidate: _State) -> None:
    bin_index = round(log(candidate.period) * 55) if candidate.period else None
    key = candidate.meter, candidate.phase, bin_index
    best = states.get(key)
    if best is None or best.score < candidate.score:
        states[key] = candidate


def _backtrack(state: _State) -> tuple[_State, ...]:
    selected = []
    while state is not None:
        selected.append(state)
        state = state.previous
    return tuple(reversed(selected))


def _meter_anchors(
    beats: list[BeatEvent], meters: list[int], section_sizes: list[int]
) -> tuple[MeterChange, ...]:
    changes: dict[float, int] = {}
    start = 0
    for size, next_size in zip(section_sizes, [*section_sizes[1:], 0], strict=False):
        end = start + size
        section = zip(beats[start:end], meters[start:end], strict=True)
        # A separated section can restart its bar phase with the same meter.
        for meter, group in groupby(section, key=lambda beat_meter: beat_meter[1]):
            if meter:
                first, _ = next(group)
                anchor = (
                    first
                    if first.is_downbeat
                    else next((beat for beat, _ in group if beat.is_downbeat), first)
                )
                changes[anchor.time_seconds] = meter
        resumed = next(
            (i for i in range(end, end + next_size) if meters[i] and beats[i].is_downbeat), None
        )
        phase = beats[end - 1].beat_in_bar or 0
        partial = end - phase
        if resumed is not None and 0 < phase < meters[end - 1] and partial >= start:
            # Count any pickup after the gap into the incomplete bar.
            length = resumed - partial
            if beats[partial].is_downbeat and length != meters[end - 1]:
                changes[beats[partial].time_seconds] = length
        elif resumed is not None and phase == meters[end - 1] > 0 and resumed > end:
            changes[beats[end].time_seconds] = resumed - end
        start = end
    return tuple(MeterChange(time, meter) for time, meter in changes.items())


class StructuredDecoder:
    """Beam-pruned Viterbi search over beat timing, bar phase, and meter."""

    name = "structured"
    preset = "structured-v1"
    fade_policies: tuple[FadePolicy, ...] = ("performance", "bounded-grid", "grid")

    def __init__(self, config: StructuredConfig | None = None) -> None:
        self.config = StructuredConfig() if config is None else config

    def _continuity(
        self, evidence: _Evidence, index: int, period: float, previous: _State
    ) -> float:
        if not previous.period:
            return 0.0
        change = abs(log(period / previous.period))
        if change > self.config.max_log_period_change:
            return float("inf")
        return self.config.continuity_weight * change**2

    def _meter_transition_cost(
        self, evidence: _Evidence, index: int, period: float, meter: int
    ) -> float:
        return 0.0

    def _prune(self, states: Sequence[_State]) -> list[_State]:
        return sorted(states, key=lambda state: state.score, reverse=True)[: self.config.beam_width]

    def _decode_segment(
        self,
        candidates: list[_Candidate],
        obs: RhythmObservations,
        offset: int,
        *,
        use_posteriors: bool = True,
    ) -> tuple[_Path | None, _Evidence]:
        cfg = self.config
        meters = _possible_meters(candidates, obs, cfg, use_posteriors=use_posteriors)
        evidence = _Evidence(obs, candidates, meters, cfg, use_posteriors=use_posteriors)
        skips = np.r_[0.0, np.cumsum([max(0.0, c.strength - 0.5) for c in candidates])]
        locks = np.r_[0, np.cumsum([c.locked for c in candidates])]
        low, high = 60 / cfg.tempo_max_bpm, 60 / cfg.tempo_min_bpm
        times = [candidate.time for candidate in candidates]
        layers: list[list[_State]] = []
        endings = []
        for i, candidate in enumerate(candidates):
            emissions = evidence.emissions[i]
            states: dict = {}
            if not locks[i] and candidate.source != "inferred":
                for (meter, phase), emission in emissions.items():
                    state = _State(
                        i, emission - cfg.skipped_peak_weight * skips[i], 0, meter, phase, None
                    )
                    _path_better(states, state)

            left = bisect_left(times, candidate.time - high - TIME_TOLERANCE_SECONDS, 0, i)
            right = bisect_right(times, candidate.time - low + TIME_TOLERANCE_SECONDS, left, i)
            for j in range(left, right):
                if locks[i] != locks[j + 1]:
                    continue
                period = candidate.time - times[j]
                base = evidence.tempo_score(i, period) - cfg.skipped_peak_weight * (
                    skips[i] - skips[j + 1]
                )
                for previous in layers[j]:
                    cost = self._continuity(evidence, i, period, previous)
                    if cost == float("inf"):
                        continue
                    meter = previous.meter
                    phase = 1 + previous.phase % meter if meter else 0
                    score = previous.score + base - cost
                    emission = emissions.get((meter, phase))
                    if emission is not None:
                        meter_cost = self._meter_transition_cost(evidence, i, period, meter)
                        _path_better(
                            states,
                            _State(
                                i, score + emission - meter_cost, period, meter, phase, previous
                            ),
                        )
                    if phase == 1:
                        for alternative in meters:
                            change = emissions.get((alternative, 1))
                            if alternative != meter and change is not None:
                                meter_cost = self._meter_transition_cost(
                                    evidence, i, period, alternative
                                )
                                _path_better(
                                    states,
                                    _State(
                                        i,
                                        score + change - cfg.meter_change_penalty - meter_cost,
                                        period,
                                        alternative,
                                        1,
                                        previous,
                                    ),
                                )

            layer = self._prune(list(states.values()))
            layers.append(layer)
            if locks[-1] == locks[i + 1] and candidate.source != "inferred":
                ending_cost = cfg.skipped_peak_weight * (skips[-1] - skips[i + 1])
                endings.extend((state.score - ending_cost, state) for state in layer)

        if not endings:
            return None, evidence
        endings.sort(key=lambda pair: pair[0], reverse=True)
        score, best = endings[0]
        if score <= 0 and not locks[-1]:
            return None, evidence
        margin = float(score - endings[1][0]) if len(endings) > 1 else None
        alternative = next(
            (
                60 / state.period
                for contender_score, state in endings[1:]
                if state.period
                and best.period
                and contender_score >= score - 5
                and abs(log(state.period / best.period)) >= 0.35
            ),
            None,
        )
        chosen = tuple(
            replace(state, index=state.index + offset, previous=None) for state in _backtrack(best)
        )
        return _Path(chosen, margin, alternative), evidence

    def _decode_sections(
        self,
        candidates: list[_Candidate],
        obs: RhythmObservations,
        low: int,
        high: int,
    ) -> Iterator[tuple[int, int, _Path | None, _Evidence]]:
        segment = candidates[low:high]
        path, evidence = self._decode_segment(segment, obs, low)
        gaps = [low + cut for cut in _weak_gap_cuts(segment, self.config)]
        if path is None and gaps:
            for start, end in pairwise([low, *gaps, high]):
                yield from self._decode_sections(candidates, obs, start, end)
            return

        # A weak stretch can be part of a valid path. Only retry omitted
        # sections when a wide gap separated them from the selected path.
        before = after = None
        if path is not None:
            prefix = [cut for cut in gaps if cut <= path.states[0].index]
            suffix = [cut for cut in gaps if cut > path.states[-1].index]
            head = _supported_run(candidates, low, path.states[0].index, self.config)
            tail = _supported_run(candidates, path.states[-1].index + 1, high, self.config)
            if prefix:
                before = prefix[-1]
            elif head is not None:
                before = head[1]
            if suffix:
                after = suffix[0]
            elif tail is not None:
                after = tail[0]
        if before is not None:
            yield from self._decode_sections(candidates, obs, low, before)
        yield low, high, path, evidence
        if after is not None:
            yield from self._decode_sections(candidates, obs, after, high)

    def _extend(
        self,
        beats: list[BeatEvent],
        meters: list[int],
        start: float,
        end: float,
        policy: FadePolicy,
        audio_end: float,
        section_sizes: list[int],
    ) -> tuple[list[BeatEvent], list[BeatEvent]]:
        if policy == "performance" or len(beats) < 3:
            return [], []
        cfg = self.config
        prepended, appended = [], []
        for direction, side, group, meter, boundary in (
            (-1, prepended, beats[: min(5, section_sizes[0])], meters[0], start),
            (1, appended, beats[-min(5, section_sizes[-1]) :], meters[-1], end),
        ):
            if len(group) < 3:
                continue
            anchor = group[0 if direction == -1 else -1]
            intervals = [b.time_seconds - a.time_seconds for a, b in pairwise(group)]
            period = median(intervals)
            support = median(beat.confidence for beat in group)
            if (
                support < cfg.extrapolation_min_confidence
                or not (60 / cfg.tempo_max_bpm <= period <= 60 / cfg.tempo_min_bpm)
                or max(abs(interval - period) for interval in intervals)
                > cfg.extrapolation_stability * period
            ):
                continue
            limit = abs(boundary - anchor.time_seconds)
            if direction < 0 and boundary == 0:
                limit += cfg.extrapolation_edge_seconds
            elif direction > 0 and boundary == audio_end:
                limit = max(0.0, limit - cfg.extrapolation_edge_seconds)
            if policy == "bounded-grid":
                limit = min(limit, cfg.bounded_grid_seconds, cfg.bounded_grid_beats * period)
            count = int((limit + TIME_TOLERANCE_SECONDS) / period)
            for step in range(1, count + 1):
                time = anchor.time_seconds + direction * step * period
                time = min(max(time, start), end)
                phase = (
                    1 + (anchor.beat_in_bar - 1 + direction * step) % meter
                    if anchor.beat_in_bar is not None and meter
                    else None
                )
                side.append(
                    BeatEvent(
                        time,
                        None,
                        phase,
                        phase == 1,
                        support * cfg.extrapolation_decay**step,
                        "extrapolated",
                    )
                )
        return list(reversed(prepended)), appended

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
        candidates = _candidates(obs, hints, start, end, self.config)
        cuts = _segment_cuts(candidates, self.config)
        beats, meters, diagnostics, warnings = [], [], [], []
        section_sizes = []
        sections = (
            section
            for start, end in pairwise(cuts)
            if start < end
            for section in self._decode_sections(candidates, obs, start, end)
        )
        for low, high, path, evidence in sections:
            if path is None:
                if any(c.locked for c in candidates[low:high]):
                    warnings.append("No valid structured path satisfies all locked hints.")
                    beats, meters, diagnostics, section_sizes = [], [], [], []
                    break
                continue
            if len(path.states) == 1 and not candidates[path.states[0].index].locked:
                warnings.append("Skipped isolated evidence without a supported beat interval.")
                continue
            if path.posterior_fallback:
                first = candidates[path.states[0].index].time
                last = candidates[path.states[-1].index].time
                warnings.append(
                    f"Adaptive decoding used beat and downbeat evidence at {first:.3f}–{last:.3f} s "
                    "after the model's tempo or meter probabilities excluded most strong onsets."
                )
            section_sizes.append(len(path.states))
            for state in path.states:
                candidate = candidates[state.index]
                is_downbeat = state.phase == 1 or (
                    state.meter == 0 and (candidate.down > 0.6 or candidate.downbeat_locked)
                )
                phase = state.phase or (1 if is_downbeat else None)
                strength = max(candidate.strength, candidate.hint_strength)
                beats.append(
                    BeatEvent(candidate.time, None, phase, is_downbeat, strength, candidate.source)
                )
                meters.append(state.meter)
            diagnostics.append(
                {
                    "start": candidates[path.states[0].index].time,
                    "end": candidates[path.states[-1].index].time,
                    "path_margin": path.margin,
                    "path_confidence": None if path.margin is None else 1 - exp(-path.margin),
                    "alternative_bpm": path.alternative_bpm,
                    "tempo_confidence": [
                        evidence.tempo_confidence(state.index - low) for state in path.states
                    ],
                    "meter_confidence": [
                        evidence.meter_support[state.index - low].get(state.meter)
                        for state in path.states
                    ],
                    "phase_confidence": [
                        (
                            candidates[state.index].down
                            if state.phase == 1
                            else candidates[state.index].other
                        )
                        if state.meter
                        else None
                        for state in path.states
                    ],
                }
            )
        if beats:
            before, after = self._extend(
                beats, meters, start, end, fade_policy, obs.duration_seconds, section_sizes
            )
            beats = [*before, *beats, *after]
            meters = [*([meters[0]] * len(before)), *meters, *([meters[-1]] * len(after))]
            section_sizes[0] += len(before)
            section_sizes[-1] += len(after)
        elif not warnings:
            warnings.append("Insufficient beat evidence for a structured tempo map.")

        meter_changes = _meter_anchors(beats, meters, section_sizes)
        nodes = tuple(
            TempoNode(
                a.time_seconds,
                60 / (b.time_seconds - a.time_seconds),
                min(a.confidence, b.confidence),
                "inferred",
            )
            for a, b in pairwise(beats)
        )
        beats = tuple(
            replace(beat, bpm_to_next=nodes[i].bpm if i < len(nodes) else None)
            for i, beat in enumerate(beats)
        )
        return TempoMap(
            obs.duration_seconds,
            beats=beats,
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
                "decoder_preset": self.preset,
                "decoder_config": asdict(self.config),
                "hints": [asdict(hint) for hint in hints],
                "observations": obs.metadata,
                "path_segments": diagnostics,
            },
        )
