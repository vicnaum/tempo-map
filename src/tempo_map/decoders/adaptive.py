"""Structured decoding with local continuity and octave-ambiguity evidence."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import log

from .._validation import positive
from ..observations import RhythmObservations
from .direct import _nearest
from .structured import (
    StructuredConfig,
    StructuredDecoder,
    _Candidate,
    _Evidence,
    _Path,
    _State,
)


@dataclass(frozen=True)
class AdaptiveConfig(StructuredConfig):
    max_log_period_change: float = 0.48
    extrapolation_min_confidence: float = 0.6
    octave_penalty: float = 4.0
    octave_log_distance: float = 0.42
    weak_evidence_weight: float = 0.45
    tempo_step_advantage: float = 0.40
    supported_max_log_period_change: float = 0.76

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in (
            "octave_penalty",
            "octave_log_distance",
            "weak_evidence_weight",
            "tempo_step_advantage",
            "supported_max_log_period_change",
        ):
            object.__setattr__(self, name, positive(getattr(self, name), name))
        if self.weak_evidence_weight > 1:
            raise ValueError("weak_evidence_weight must be at most one")


class AdaptiveDecoder(StructuredDecoder):
    name = "adaptive"
    preset = "adaptive-v1"

    def __init__(self, config: AdaptiveConfig | None = None) -> None:
        self.config = AdaptiveConfig() if config is None else config

    def _decode_segment(
        self,
        candidates: list[_Candidate],
        obs: RhythmObservations,
        offset: int,
        *,
        use_posteriors: bool = True,
    ) -> tuple[_Path | None, _Evidence]:
        path, evidence = super()._decode_segment(
            candidates, obs, offset, use_posteriors=use_posteriors
        )
        if not use_posteriors or (obs.meter_probability is None and obs.tempo_probability is None):
            return path, evidence

        anchors = {
            offset + i
            for i, candidate in enumerate(candidates)
            if candidate.strength >= self.config.restart_threshold
            and candidate.source != "inferred"
        }
        kept = 0 if path is None else sum(state.index in anchors for state in path.states)
        if len(anchors) < 3 or 2 * kept >= len(anchors):
            return path, evidence

        # A conflicting head can suppress an entire section or leave only a lock.
        recovered, fallback_evidence = super()._decode_segment(
            candidates, obs, offset, use_posteriors=False
        )
        if recovered is None or sum(state.index in anchors for state in recovered.states) <= kept:
            return path, evidence
        return replace(recovered, posterior_fallback=True), fallback_evidence

    def _event_step_supported(
        self,
        evidence: _Evidence,
        index: int,
        period: float,
        previous: _State,
    ) -> bool:
        cfg = self.config
        now, before = evidence.times[index], evidence.times[previous.index]
        resolution = min(period, previous.period) * cfg.virtual_period_tolerance

        def strong(time: float) -> bool:
            nearby = _nearest(evidence.times, time, resolution)
            return (
                nearby is not None
                and evidence.candidates[nearby].strength >= cfg.restart_threshold
                and evidence.candidates[nearby].source != "inferred"
            )

        if not all(
            strong(time) for time in (before - previous.period, now, now + period, now + 2 * period)
        ):
            return False
        if period > previous.period:
            return not any(
                strong(time) for time in (before + previous.period, now + previous.period)
            )
        return not any(
            strong(time) for time in (before - period, before - previous.period - period)
        )

    def _continuity(
        self, evidence: _Evidence, index: int, period: float, previous: _State
    ) -> float:
        if not previous.period:
            return 0.0
        cfg = self.config
        change = abs(log(period / previous.period))
        advantage = evidence.tempo_score(index, period) - evidence.tempo_score(
            index, previous.period
        )
        supported_step = advantage > cfg.tempo_step_advantage
        limit = cfg.max_log_period_change * (1.3 if supported_step else 1.0)
        if limit < change <= cfg.supported_max_log_period_change:
            following = _nearest(
                evidence.times,
                evidence.times[index] + period,
                period * cfg.virtual_period_tolerance,
            )
            following_support = (
                following is not None
                and evidence.tempo_score(following, period)
                - evidence.tempo_score(following, previous.period)
                > cfg.tempo_step_advantage
            )
            # A tempo head can still favor the previous period at the first new onset.
            if (supported_step and following_support) or (
                (following_support or evidence.tempo_confidence(index) is None)
                and self._event_step_supported(evidence, index, period, previous)
            ):
                supported_step = True
                limit = cfg.supported_max_log_period_change
        if change > limit:
            return float("inf")
        if supported_step:
            weight = cfg.weak_evidence_weight
        else:
            clarity = evidence.tempo_confidence(index)
            if clarity is None:
                clarity = float(evidence.local_bar_length(index) is not None)
            weight = cfg.weak_evidence_weight + (1 - cfg.weak_evidence_weight) * clarity
        return cfg.continuity_weight * weight * change**2

    def _meter_transition_cost(
        self, evidence: _Evidence, index: int, period: float, meter: int
    ) -> float:
        if not meter:
            return 0.0
        bar = evidence.local_bar_length(index)
        if bar is None:
            return 0.0
        disagreement = abs(log(period * meter / bar))
        return (
            self.config.octave_penalty if disagreement >= self.config.octave_log_distance else 0.0
        )

    def _prune(self, states: Sequence[_State]) -> list[_State]:
        ranked = sorted(states, key=lambda state: state.score, reverse=True)
        if not ranked or self.config.beam_width == 1:
            return ranked[: self.config.beam_width]
        anchor = next((state for state in ranked if state.period), None)
        if anchor is None:
            return ranked[: self.config.beam_width]
        alternative = next(
            (
                state
                for state in ranked
                if state.period
                and abs(log(state.period / anchor.period)) >= self.config.octave_log_distance
                and state.score >= anchor.score - 2 * self.config.octave_penalty
            ),
            None,
        )
        if alternative is None:
            return ranked[: self.config.beam_width]
        selected = [state for state in ranked if state is not alternative][
            : self.config.beam_width - 1
        ]
        return [*selected, alternative]
