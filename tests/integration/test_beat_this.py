import os
from pathlib import Path

import numpy as np
import pytest

from tempo_map.audio import AudioBuffer
from tempo_map.models.base import validate_model_output
from tempo_map.models.beat_this import BeatThisModel

CHECKPOINT = os.environ.get("TEMPO_MAP_BEAT_THIS_CHECKPOINT")
pytestmark = pytest.mark.skipif(CHECKPOINT is None, reason="set local Beat This checkpoint path")


def test_cpu_events_and_dense_on_short_mono_and_stereo():
    assert CHECKPOINT is not None
    samples = np.zeros(2 * 22050, dtype=np.float32)
    samples[::11025] = 0.8
    for mode in ("events", "dense"):
        model = BeatThisModel(Path(CHECKPOINT), mode=mode, offline=True)
        for pcm in (samples, np.stack((samples, samples), axis=-1)):
            audio = AudioBuffer(pcm, 22050)
            observations = validate_model_output(model, audio, model.analyze(audio))
            if mode == "events":
                assert np.all(observations.event_beats_seconds <= 2.0)
            else:
                assert observations.frame_count == 101
                assert np.all(
                    (0 <= observations.beat_probability) & (observations.beat_probability <= 1)
                )


def test_shorter_than_frontend_padding_retains_only_original_frame():
    assert CHECKPOINT is not None
    model = BeatThisModel(Path(CHECKPOINT), mode="dense", offline=True)
    audio = AudioBuffer(np.ones(6), 44100)
    assert model.analyze(audio).frame_count == 1
