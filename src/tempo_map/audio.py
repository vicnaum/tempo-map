"""File decoding and sample-major floating-point PCM."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import resample_poly

from ._validation import integer


@dataclass(frozen=True, eq=False)
class AudioBuffer:
    """Native-rate PCM with shape (samples, channels)."""

    samples: NDArray[np.float32]
    sample_rate: int

    def __post_init__(self) -> None:
        rate = integer(self.sample_rate, "sample_rate", minimum=1)
        samples = np.asarray(self.samples)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2 or samples.shape[1] == 0:
            raise ValueError("PCM must have shape (samples, channels) with at least one channel")
        if samples.dtype.kind not in "iuf":
            raise ValueError("PCM must contain real numbers")
        limit = np.finfo(np.float32).max
        if not (-limit <= samples.min(initial=0) and samples.max(initial=0) <= limit):
            raise ValueError("PCM must contain finite float32 values")
        samples = np.array(samples, dtype=np.float32, copy=True, order="C")
        samples.setflags(write=False)
        object.__setattr__(self, "sample_rate", rate)
        object.__setattr__(self, "samples", samples)

    @property
    def channels(self) -> int:
        return self.samples.shape[1]

    @property
    def duration_seconds(self) -> float:
        return self.samples.shape[0] / self.sample_rate

    def mono(self) -> "AudioBuffer":
        if self.channels == 1:
            return self
        return AudioBuffer(self.samples.mean(axis=1, dtype=np.float64), self.sample_rate)

    def resample(self, sample_rate: int) -> "AudioBuffer":
        sample_rate = integer(sample_rate, "sample_rate", minimum=1)
        if sample_rate == self.sample_rate:
            return self
        if not len(self.samples):
            return AudioBuffer(self.samples, sample_rate)
        factor = gcd(self.sample_rate, sample_rate)
        samples = resample_poly(self.samples, sample_rate // factor, self.sample_rate // factor)
        return AudioBuffer(samples, sample_rate)


def load_audio(path: str | Path) -> AudioBuffer:
    """Read an audio file without changing its sample rate or channels."""
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return AudioBuffer(samples, sample_rate)
