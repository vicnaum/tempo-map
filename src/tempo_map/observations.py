"""Validated, backend-independent rhythm evidence."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ._validation import (
    TIME_TOLERANCE_SECONDS,
    JSONValue,
    freeze_mapping,
    integer,
    nonnegative,
    positive,
    text,
)
from .capabilities import ModelCapability

_STREAMS = {
    "beat_probability": ModelCapability.BEAT_DENSE,
    "downbeat_probability": ModelCapability.DOWNBEAT_DENSE,
    "non_downbeat_probability": ModelCapability.NON_DOWNBEAT_DENSE,
    "tempo_probability": ModelCapability.TEMPO_DENSE,
    "meter_probability": ModelCapability.METER_DENSE,
    "event_beats_seconds": ModelCapability.EVENT_BEATS,
    "event_downbeats_seconds": ModelCapability.EVENT_DOWNBEATS,
}


def _real_array(values: NDArray, name: str) -> NDArray:
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite real numbers")
    return array


def _snapshot(values: NDArray, dtype: type) -> NDArray:
    snapshot = np.array(values, dtype=dtype, copy=True, order="C")
    snapshot.setflags(write=False)
    return snapshot


@dataclass(frozen=True, eq=False)
class RhythmObservations:
    frame_rate_hz: float
    frame_count: int
    duration_seconds: float
    backend_name: str
    model_identifier: str

    beat_probability: NDArray[np.float32] | None = None
    downbeat_probability: NDArray[np.float32] | None = None
    non_downbeat_probability: NDArray[np.float32] | None = None
    tempo_probability: NDArray[np.float32] | None = None
    tempo_values_bpm: NDArray[np.float32] | None = None
    meter_probability: NDArray[np.float32] | None = None
    meter_values: NDArray[np.int32] | None = None
    event_beats_seconds: NDArray[np.float64] | None = None
    event_downbeats_seconds: NDArray[np.float64] | None = None
    valid_frame_mask: NDArray[np.bool_] | None = None
    metadata: Mapping[str, JSONValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rate = positive(self.frame_rate_hz, "frame_rate_hz")
        count = integer(self.frame_count, "frame_count", minimum=0)
        duration = nonnegative(self.duration_seconds, "duration_seconds")
        text(self.backend_name, "backend_name")
        text(self.model_identifier, "model_identifier")
        object.__setattr__(self, "frame_rate_hz", rate)
        object.__setattr__(self, "frame_count", count)
        object.__setattr__(self, "duration_seconds", duration)
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))

        last_valid = count - 1
        if self.valid_frame_mask is not None:
            mask = np.asarray(self.valid_frame_mask)
            if mask.shape != (count,) or mask.dtype.kind != "b":
                raise ValueError("valid_frame_mask must be boolean with shape (frame_count,)")
            valid = np.flatnonzero(mask)
            last_valid = int(valid[-1]) if valid.size else -1
            object.__setattr__(self, "valid_frame_mask", _snapshot(mask, np.bool_))
        if last_valid >= 0 and last_valid / rate > duration + TIME_TOLERANCE_SECONDS:
            raise ValueError("valid frame centers cannot extend beyond the audio duration")

        for name in ("beat_probability", "downbeat_probability", "non_downbeat_probability"):
            self._set_probability(name, (count,))
        self._set_distribution("tempo_probability", "tempo_values_bpm", np.float32)
        self._set_distribution("meter_probability", "meter_values", np.int32)
        for name in ("event_beats_seconds", "event_downbeats_seconds"):
            values = getattr(self, name)
            if values is None:
                continue
            raw = _real_array(values, name)
            events = raw.astype(np.float64)
            if raw.dtype.kind == "f" and raw.dtype.itemsize < events.dtype.itemsize:
                # Snap a narrow representation of the exact source endpoint.
                if duration <= np.finfo(raw.dtype).max:
                    events[(events > duration) & (raw == raw.dtype.type(duration))] = duration
            if (
                events.ndim != 1
                or not np.isfinite(events).all()
                or np.any(events < 0)
                or np.any(events > duration)
                or np.any(events[1:] < events[:-1])
            ):
                raise ValueError(f"{name} must be sorted timestamps within the audio duration")
            object.__setattr__(self, name, _snapshot(events, np.float64))

    def _set_probability(self, name: str, shape: tuple[int, ...]) -> None:
        values = getattr(self, name)
        if values is None:
            return
        array = _real_array(values, name)
        if array.shape != shape or np.any((array < 0) | (array > 1)):
            raise ValueError(f"{name} must have shape {shape} and values in [0, 1]")
        object.__setattr__(self, name, _snapshot(array, np.float32))

    def _set_distribution(self, head_name: str, values_name: str, dtype: type) -> None:
        head, values = getattr(self, head_name), getattr(self, values_name)
        if head is None and values is None:
            return
        if head is None or values is None:
            raise ValueError(f"{head_name} and {values_name} must be provided together")
        axis = _real_array(values, values_name)
        axis = axis.astype(np.float64, copy=False)
        maximum = np.iinfo(dtype).max if dtype is np.int32 else np.finfo(dtype).max
        if axis.ndim != 1 or axis.size == 0 or np.any((axis < 0) | (axis > maximum)):
            raise ValueError(f"{values_name} must be a nonempty axis of valid class values")
        if dtype is np.int32 and np.any(axis != np.floor(axis)):
            raise ValueError(f"{values_name} must contain integer meter classes")
        axis = _snapshot(axis, dtype)
        if np.unique(axis).size != axis.size:
            raise ValueError(f"{values_name} must contain unique class values")
        self._set_probability(head_name, (self.frame_count, axis.size))
        object.__setattr__(self, values_name, axis)

    @property
    def capabilities(self) -> ModelCapability:
        present = ModelCapability(0)
        for stream, flag in _STREAMS.items():
            if getattr(self, stream) is not None:
                present |= flag
        return present
