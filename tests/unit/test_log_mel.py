import numpy as np
import pytest

from tempo_map.audio import AudioBuffer
from tempo_map.frontends.log_mel import (
    HintChannels,
    encode_hints,
    extract_features,
    feature_windows,
    hz_to_mel,
    mel_to_hz,
    window_weights,
)
from tempo_map.hints import RhythmHint


def test_slaney_mapping_has_the_expected_breakpoint_and_inverts():
    frequencies = np.array([27.5, 999.0, 1000.0, 2000.0, 16000.0])
    mel = hz_to_mel(frequencies)
    assert mel[2] == 15
    assert mel[3] == pytest.approx(25.08188, abs=1e-5)
    np.testing.assert_allclose(mel_to_hz(mel), frequencies, atol=1e-4)


def test_centered_frames_include_exact_hop_endpoint():
    impulse = np.zeros(441, dtype=np.float32)
    impulse[0] = 1.0
    values = extract_features(AudioBuffer(impulse, 44100))
    assert values.shape == (2, 128)
    assert values[0].mean() > values[1].mean()
    assert values.max() == 1
    assert not extract_features(AudioBuffer(np.full(441, 1e-10), 44100)).any()


@pytest.mark.parametrize(
    ("count", "starts"), [(1, [0]), (4096, [0]), (4097, [0, 3584]), (8400, [0, 3584, 7168])]
)
@pytest.mark.parametrize("aggregation", ["crossfade", "keep-first", "keep-center"])
def test_padding_and_overlap_cover_each_valid_frame_once(count, starts, aggregation):
    values = np.ones((count, 131), dtype=np.float32)
    windows = list(feature_windows(values))
    assert [start for start, valid, data in windows] == starts
    total = np.zeros(count)
    for start, valid, window in windows:
        assert window.shape == (4096, 131)
        assert not window[valid:].any()
        total[start : start + valid] += window_weights(start, valid, count, aggregation)
    np.testing.assert_allclose(total, 1)


def test_conditioning_defaults_to_zero_and_maps_only_explicit_slots():
    hints = [RhythmHint(0.124, "beat", 0.6), RhythmHint(0.29, "downbeat", locked=True)]
    assert not encode_hints(30, hints, None).any()
    channels = encode_hints(30, hints, HintChannels(2, 0))
    assert np.count_nonzero(channels) == 2
    assert channels[12, 2] == pytest.approx(0.6)
    assert channels[29, 0] == 1
