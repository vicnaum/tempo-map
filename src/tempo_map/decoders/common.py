"""Shared decoder interface and analysis request validation."""

from collections.abc import Collection, Sequence
from typing import Literal, Protocol

from ..hints import RhythmHint
from ..observations import RhythmObservations
from ..result import TempoMap

FadePolicy = Literal["performance", "grid", "bounded-grid"]


class Decoder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def fade_policies(self) -> Collection[FadePolicy]: ...

    def decode(
        self,
        observations: RhythmObservations,
        *,
        hints: Sequence[RhythmHint] = (),
        relevant_start_seconds: float | None = None,
        relevant_end_seconds: float | None = None,
        fade_policy: FadePolicy = "performance",
    ) -> TempoMap: ...


def validate_fade_policy(decoder: Decoder, fade_policy: FadePolicy) -> None:
    if fade_policy not in decoder.fade_policies:
        choices = ", ".join(sorted(decoder.fade_policies))
        raise ValueError(
            f"{decoder.name} does not support fade policy {fade_policy!r}. Use {choices}"
        )


def hints_in_range(
    hints: Sequence[RhythmHint], duration: float, start: float, end: float
) -> tuple[RhythmHint, ...]:
    if any(not isinstance(hint, RhythmHint) or hint.time_seconds > duration for hint in hints):
        raise ValueError("hints must be RhythmHint values within the audio duration")
    return tuple(
        sorted(
            (hint for hint in hints if start <= hint.time_seconds <= end),
            key=lambda hint: (hint.time_seconds, hint.kind, hint.locked, hint.strength),
        )
    )
