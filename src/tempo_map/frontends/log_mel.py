"""Centered Slaney log-mel frontend for the local ONNX contract."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..audio import AudioBuffer
from ..hints import RhythmHint

SAMPLE_RATE = 44100
FRAME_RATE_HZ = 100.0
HOP = 441
FFT_SIZE = 2048
MEL_BANDS = 128
MODEL_CHANNELS = 131
WINDOW = 4096
OVERLAP = 512
STRIDE = WINDOW - OVERLAP
NORMALIZATION_OFFSET = 1e-6
Aggregation = Literal["crossfade", "keep-first", "keep-center"]


@dataclass(frozen=True)
class HintChannels:
    """Explicit, user-supplied indices within the three conditioning channels."""

    beat: int
    downbeat: int

    def __post_init__(self) -> None:
        indices = self.beat, self.downbeat
        if any(type(index) is not int or index not in range(3) for index in indices):
            raise ValueError("Hint channel indices must be integers between 0 and 2")
        if self.beat == self.downbeat:
            raise ValueError("Beat and downbeat hint channels must be distinct")


def hz_to_mel(hz: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(hz < 1000, 0.015 * hz, 15 + 14.54507923 * np.log(np.maximum(hz, 1000) / 1000))


def mel_to_hz(mel: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(mel < 15, 66.666664 * mel, 1000 * np.exp((mel - 15) / 14.54507923))


@lru_cache(maxsize=1)
def _window_and_filters() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    window = np.sin(np.pi * np.arange(FFT_SIZE) / FFT_SIZE) ** 2
    low, high = hz_to_mel(np.array([27.5, 16000]))
    edges = mel_to_hz(np.linspace(low, high, MEL_BANDS + 2))
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    bins = (np.arange(FFT_SIZE // 2) * SAMPLE_RATE / FFT_SIZE)[:, None]
    rising = (bins - left) / (center - left)
    falling = (right - bins) / (right - center)
    filters = np.maximum(0, np.minimum(rising, falling)) * (2 / (right - left))
    return window, filters


def extract_features(audio: AudioBuffer) -> NDArray[np.float32]:
    """Extract normalized log-mel frames, including finite features near silence."""
    samples = audio.mono().resample(SAMPLE_RATE).samples[:, 0]
    count = len(audio.samples) * int(FRAME_RATE_HZ) // audio.sample_rate + 1
    padded = np.pad(samples, FFT_SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP][:count]
    window, filters = _window_and_filters()
    log_mel = np.empty((len(frames), MEL_BANDS))
    for start in range(0, len(frames), 1024):
        block = frames[start : start + 1024]
        spectrum = np.fft.rfft(block * window, axis=1)[:, : FFT_SIZE // 2]
        log_mel[start : start + len(block)] = np.log1p(np.square(np.abs(spectrum)) @ filters)

    low, high = float(log_mel.min()) + NORMALIZATION_OFFSET, float(log_mel.max())
    if high <= low:
        return np.zeros(log_mel.shape, dtype=np.float32)
    return ((log_mel - low) / (high - low)).astype(np.float32)


def encode_hints(
    count: int, hints: Sequence[RhythmHint], channels: HintChannels | None
) -> NDArray[np.float32]:
    encoded = np.zeros((count, 3), dtype=np.float32)
    if channels is not None and count:
        for hint in hints:
            frame = min(round(hint.time_seconds * FRAME_RATE_HZ), count - 1)
            channel = channels.beat if hint.kind == "beat" else channels.downbeat
            encoded[frame, channel] = max(encoded[frame, channel], hint.strength)
    return encoded


def feature_windows(
    features: NDArray[np.float32],
) -> Iterator[tuple[int, int, NDArray[np.float32]]]:
    if features.ndim != 2 or features.shape[1] != MODEL_CHANNELS:
        raise ValueError(f"Expected feature shape (frames, {MODEL_CHANNELS})")
    for start in range(0, len(features), STRIDE):
        block = features[start : start + WINDOW]
        valid = len(block)
        window = np.zeros((WINDOW, MODEL_CHANNELS), dtype=np.float32)
        window[:valid] = block
        yield start, valid, window
        if start + valid == len(features):
            break


def window_weights(start: int, valid: int, count: int, aggregation: Aggregation) -> NDArray:
    weights = np.ones(valid, dtype=np.float32)
    has_next = start + valid < count
    if aggregation == "crossfade":
        ramp = np.arange(OVERLAP, dtype=np.float32) / OVERLAP
        if start:
            weights[:OVERLAP] = ramp
        if has_next:
            weights[-OVERLAP:] = 1 - ramp
    elif aggregation == "keep-first":
        if start:
            weights[:OVERLAP] = 0
    elif aggregation == "keep-center":
        if start:
            weights[: OVERLAP // 2] = 0
        if has_next:
            weights[-(OVERLAP // 2) :] = 0
    else:
        raise ValueError(f"Unknown aggregation {aggregation!r}")
    return weights
