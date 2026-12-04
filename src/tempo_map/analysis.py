"""Run an offline adapter and decoder against the same source timeline."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace

import numpy as np

from . import __version__
from .audio import AudioBuffer
from .decoders.common import Decoder, FadePolicy, hints_in_range, validate_fade_policy
from .decoders.direct import DirectDecoder
from .hints import RhythmHint
from .models.base import RhythmModel, conditioning_hints, validate_model_output
from .observations import RhythmObservations
from .profiling import TimingSink, timed
from .result import TempoMap, resolve_range


def analyze(
    audio: AudioBuffer,
    *,
    model: RhythmModel,
    decoder: Decoder | None = None,
    hints: Sequence[RhythmHint] = (),
    relevant_start_seconds: float | None = None,
    relevant_end_seconds: float | None = None,
    fade_policy: FadePolicy = "performance",
    observation_sink: Callable[[RhythmObservations], None] | None = None,
    timing: TimingSink | None = None,
) -> TempoMap:
    decoder = DirectDecoder() if decoder is None else decoder
    duration = audio.duration_seconds
    start, end = resolve_range(duration, relevant_start_seconds, relevant_end_seconds)
    validate_fade_policy(decoder, fade_policy)
    hints = hints_in_range(hints, duration, start, end)

    if not np.any(audio.samples):
        return TempoMap(
            duration,
            relevant_start_seconds=relevant_start_seconds,
            relevant_end_seconds=relevant_end_seconds,
            warnings=("Audio is empty or contains only digital silence.",),
            audio_sample_rate=audio.sample_rate,
            audio_channels=audio.channels,
            analysis={
                "backend": model.name,
                "model": None,
                "decoder": decoder.name,
                "fade_policy": fade_policy,
                "frame_rate_hz": None,
            },
            metadata={
                "package_version": __version__,
                "hints": [asdict(hint) for hint in hints],
                "inference_skipped": "silence",
            },
        )

    observations = model.analyze(audio, hints=conditioning_hints(model.capabilities, hints))
    validate_model_output(model, audio, observations)
    if observation_sink is not None:
        observation_sink(observations)
    with timed("decode", timing):
        result = decoder.decode(
            observations,
            hints=hints,
            relevant_start_seconds=relevant_start_seconds,
            relevant_end_seconds=relevant_end_seconds,
            fade_policy=fade_policy,
        )
    return replace(result, audio_sample_rate=audio.sample_rate, audio_channels=audio.channels)
