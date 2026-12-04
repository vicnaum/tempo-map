"""Render sample-aligned beat and downbeat click tracks."""

from math import ceil, pi
from pathlib import Path

import numpy as np
import soundfile as sf

from .._validation import confidence, integer, positive
from ..result import TempoMap
from ._files import atomic_file


def render_click(
    result: TempoMap,
    path: str | Path,
    *,
    sample_rate: int = 44100,
    gain: float = 0.75,
    duration_ms: float = 32.0,
    beat_hz: float = 980.0,
    downbeat_hz: float = 1540.0,
) -> None:
    rate = integer(sample_rate, "sample_rate", minimum=1)
    if rate > 0x7FFFFFFF:
        raise ValueError("Sample rate exceeds the PCM WAV limit")
    gain = confidence(gain, "gain")
    duration_ms = positive(duration_ms, "duration_ms")
    frequencies = [positive(beat_hz, "beat frequency"), positive(downbeat_hz, "downbeat frequency")]
    if max(frequencies) >= rate / 2:
        raise ValueError("Click frequencies must be below half the sample rate")

    starts = [round(beat.time_seconds * rate) for beat in result.beats]
    frames = max(ceil(result.duration_seconds * rate), max(starts, default=-1) + 1)
    samples = np.zeros(frames, dtype=np.float32)
    seconds = np.arange(ceil(duration_ms * rate / 1000)) / rate
    envelope = np.exp(-5 * seconds / (duration_ms / 1000))
    signals = [
        strength * gain * envelope * np.cos(2 * pi * frequency * seconds)
        for strength, frequency in zip((0.7, 1.0), frequencies, strict=True)
    ]
    for beat, start in zip(result.beats, starts, strict=True):
        click = signals[beat.is_downbeat]
        available = min(len(click), frames - start)
        samples[start : start + available] += click[:available]
    np.clip(samples, -1, 1, out=samples)
    with atomic_file(path) as output:
        sf.write(output, samples, rate, format="WAV", subtype="PCM_16")
