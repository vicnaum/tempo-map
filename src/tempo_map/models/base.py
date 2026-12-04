"""Protocol and contract validation for rhythm adapters."""

from collections.abc import Sequence
from typing import Protocol

from ..audio import AudioBuffer
from ..capabilities import ModelCapability
from ..hints import RhythmHint
from ..observations import RhythmObservations

_HINT_CAPABILITIES = {
    "beat": ModelCapability.BEAT_HINTS,
    "downbeat": ModelCapability.DOWNBEAT_HINTS,
}


class RhythmModel(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def capabilities(self) -> ModelCapability: ...

    def analyze(
        self, audio: AudioBuffer, *, hints: Sequence[RhythmHint] = ()
    ) -> RhythmObservations: ...


def conditioning_hints(
    capabilities: ModelCapability, hints: Sequence[RhythmHint]
) -> tuple[RhythmHint, ...]:
    return tuple(hint for hint in hints if _HINT_CAPABILITIES[hint.kind] in capabilities)


def validate_model_output(
    model: RhythmModel, audio: AudioBuffer, observations: RhythmObservations
) -> RhythmObservations:
    if not isinstance(observations, RhythmObservations):
        raise ValueError(f"{model.name} must return RhythmObservations")
    if observations.backend_name != model.name:
        raise ValueError(f"{model.name} returned observations for {observations.backend_name!r}")
    if observations.duration_seconds != audio.duration_seconds:
        raise ValueError(f"{model.name} observation duration differs from the input audio duration")

    declared = model.capabilities & ~(ModelCapability.BEAT_HINTS | ModelCapability.DOWNBEAT_HINTS)
    if declared != observations.capabilities:
        raise ValueError(
            f"{model.name} declared {declared} but returned {observations.capabilities}"
        )
    return observations
