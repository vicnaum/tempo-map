"""Model-independent timestamp hints."""

from dataclasses import dataclass
from typing import Literal

from ._validation import confidence, nonnegative


@dataclass(frozen=True)
class RhythmHint:
    time_seconds: float
    kind: Literal["beat", "downbeat"]
    strength: float = 1.0
    locked: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_seconds", nonnegative(self.time_seconds, "hint time"))
        strength = confidence(self.strength, "hint strength")
        if strength == 0:
            raise ValueError("hint strength must be positive")
        object.__setattr__(self, "strength", strength)
        if self.kind not in ("beat", "downbeat"):
            raise ValueError("hint kind must be 'beat' or 'downbeat'")
        if not isinstance(self.locked, bool):
            raise ValueError("hint locked must be a boolean")
