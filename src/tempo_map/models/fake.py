"""Scripted adapters for offline contract and decoder tests."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..audio import AudioBuffer
from ..capabilities import ModelCapability
from ..hints import RhythmHint
from ..observations import RhythmObservations


@dataclass(frozen=True)
class FakeEventModel:
    beats_seconds: ArrayLike
    downbeats_seconds: ArrayLike | None = None
    frame_rate_hz: float = 100.0

    name = "fake-events"

    @property
    def capabilities(self) -> ModelCapability:
        streams = ModelCapability.EVENT_BEATS
        if self.downbeats_seconds is not None:
            streams |= ModelCapability.EVENT_DOWNBEATS
        return streams

    def analyze(
        self, audio: AudioBuffer, *, hints: Sequence[RhythmHint] = ()
    ) -> RhythmObservations:
        if len(hints):
            raise ValueError(f"{self.name} does not support model conditioning")
        return RhythmObservations(
            frame_rate_hz=self.frame_rate_hz,
            frame_count=0,
            duration_seconds=audio.duration_seconds,
            backend_name=self.name,
            model_identifier="scripted-v1",
            event_beats_seconds=np.asarray(self.beats_seconds),
            event_downbeats_seconds=(
                None if self.downbeats_seconds is None else np.asarray(self.downbeats_seconds)
            ),
        )


@dataclass(frozen=True)
class FakeDenseModel:
    beat_probability: ArrayLike
    downbeat_probability: ArrayLike | None = None
    frame_rate_hz: float = 100.0
    valid_frame_mask: ArrayLike | None = None

    name = "fake-dense"

    @property
    def capabilities(self) -> ModelCapability:
        streams = ModelCapability.BEAT_DENSE
        if self.downbeat_probability is not None:
            streams |= ModelCapability.DOWNBEAT_DENSE
        return streams

    def analyze(
        self, audio: AudioBuffer, *, hints: Sequence[RhythmHint] = ()
    ) -> RhythmObservations:
        if len(hints):
            raise ValueError(f"{self.name} does not support model conditioning")
        beats = np.asarray(self.beat_probability)
        if beats.ndim != 1:
            raise ValueError("beat_probability must be a one-dimensional array")
        return RhythmObservations(
            frame_rate_hz=self.frame_rate_hz,
            frame_count=beats.size,
            duration_seconds=audio.duration_seconds,
            backend_name=self.name,
            model_identifier="scripted-v1",
            beat_probability=beats,
            downbeat_probability=(
                None if self.downbeat_probability is None else np.asarray(self.downbeat_probability)
            ),
            valid_frame_mask=(
                None if self.valid_frame_mask is None else np.asarray(self.valid_frame_mask)
            ),
        )
