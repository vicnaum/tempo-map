from dataclasses import replace

import numpy as np
import pytest

from tempo_map.analysis import analyze
from tempo_map.audio import AudioBuffer
from tempo_map.capabilities import ModelCapability
from tempo_map.hints import RhythmHint
from tempo_map.models.base import validate_model_output
from tempo_map.models.fake import FakeDenseModel, FakeEventModel


@pytest.mark.parametrize("channel_count", [1, 2])
@pytest.mark.parametrize(
    "model",
    [
        FakeDenseModel([0.8, 0.1, 0.0], frame_rate_hz=10),
        FakeEventModel([0.0], []),
    ],
)
def test_fake_adapter_is_deterministic_for_short_mono_and_stereo_pcm(model, channel_count):
    audio = AudioBuffer(np.ones((21, channel_count)), 100)
    first = validate_model_output(model, audio, model.analyze(audio))
    second = validate_model_output(model, audio, model.analyze(audio))
    assert first.duration_seconds == 0.21
    assert first.capabilities == model.capabilities
    assert first.backend_name == model.name
    assert first.frame_count == second.frame_count
    for name in ("beat_probability", "event_beats_seconds", "event_downbeats_seconds"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def test_contract_rejects_adapter_output_with_missing_declared_stream():
    class MalformedAdapter(FakeEventModel):
        @property
        def capabilities(self):
            return ModelCapability.EVENT_BEATS | ModelCapability.BEAT_DENSE

    audio = AudioBuffer(np.ones(40), 100)
    with pytest.raises(ValueError, match="BEAT_DENSE"):
        analyze(audio, model=MalformedAdapter([0.1]))


def test_silence_skips_model_and_keeps_source_audio_metadata():
    result = analyze(AudioBuffer(np.zeros((40, 2)), 100), model=FakeEventModel([1]))
    assert result.beats == ()
    assert result.tempo_nodes == ()
    assert result.audio_sample_rate == 100
    assert result.audio_channels == 2
    assert "silence" in result.warnings[0].lower()


def test_invalid_relevant_range_fails_before_analysis():
    audio = AudioBuffer(np.ones(100), 100)
    with pytest.raises(ValueError, match="relevant range"):
        analyze(audio, model=FakeEventModel([10.0]), relevant_end_seconds=1.01)


def test_analysis_rejects_adapter_that_changes_the_source_duration():
    class ShorterAdapter(FakeEventModel):
        def analyze(self, audio, *, hints=()):
            observations = super().analyze(audio, hints=hints)
            return replace(observations, duration_seconds=audio.duration_seconds - 1e-8)

    audio = AudioBuffer(np.ones(100), 100)
    with pytest.raises(ValueError, match="observation duration"):
        analyze(audio, model=ShorterAdapter([0.1]), relevant_end_seconds=1.0)


def test_analysis_routes_conditioning_by_kind_and_keeps_decoder_hints():
    class BeatConditionedAdapter(FakeEventModel):
        @property
        def capabilities(self):
            return ModelCapability.EVENT_BEATS | ModelCapability.BEAT_HINTS

        def analyze(self, audio, *, hints=()):
            (beat_hint,) = hints
            return FakeEventModel([beat_hint.time_seconds, 0.6]).analyze(audio)

    audio = AudioBuffer(np.ones(100), 100)
    result = analyze(
        audio,
        model=BeatConditionedAdapter([]),
        hints=[RhythmHint(0.2, "beat"), RhythmHint(0.6, "downbeat")],
    )
    assert [beat.time_seconds for beat in result.beats] == [0.2, 0.6]
    assert [beat.is_downbeat for beat in result.beats] == [False, True]
