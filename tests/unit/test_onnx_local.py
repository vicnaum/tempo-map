import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tempo_map.audio import AudioBuffer
from tempo_map.models.onnx_local import ModelLayout, OnnxLocalModel, validate_session


def test_inspection_names_incompatible_onnx_tensor():
    layout = ModelLayout()
    session = SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(name="features", shape=[1, 200, 131], type="tensor(float)")
        ],
        get_outputs=lambda: [],
    )
    with pytest.raises(ValueError, match=r"features.*4096.*200"):
        validate_session(session, layout)


def test_duplicate_onnx_output_names_are_invalid():
    with pytest.raises(ValueError, match="distinct"):
        ModelLayout(beat="same", downbeat="same")


@pytest.fixture
def onnx_model(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"fixture")
    layout = ModelLayout(input="features", beat="custom_beats")
    heads = {
        "custom_beats": (1, 0.25),
        "downbeat": (1, 0.25),
        "non_downbeat": (1, 0.25),
        "tempo": (251, 1 / 251),
        "meter": (13, 1 / 13),
    }

    def tensor(name, width):
        return SimpleNamespace(name=name, shape=[1, 4096, width], type="tensor(float)")

    def create(head, value):
        def run(names, inputs):
            features = inputs["features"]
            assert features.shape == (1, 4096, 131)
            assert features.dtype == np.float32
            outputs = []
            for name in names:
                width, probability = heads[name]
                if name == head:
                    probability = value(features)
                outputs.append(np.full((1, 4096, width), probability, dtype=np.float32))
            return outputs

        session = SimpleNamespace(
            get_inputs=lambda: [tensor("features", 131)],
            get_outputs=lambda: [tensor(name, width) for name, (width, _) in heads.items()],
            get_providers=lambda: ["CPUExecutionProvider"],
            run=run,
        )
        runtime = SimpleNamespace(
            SessionOptions=SimpleNamespace,
            InferenceSession=lambda *args, **kwargs: session,
            __version__="test",
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
        return OnnxLocalModel(path, layout=layout)

    return create


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("custom_beats", 1.5, "beat must contain probabilities"),
        ("custom_beats", np.nan, "nonfinite values for beat"),
        ("meter", 0.1, "meter rows must sum to one"),
    ],
)
def test_inspection_rejects_invalid_output_values(onnx_model, name, value, error):
    model = onnx_model(name, lambda features: value)
    with pytest.raises(ValueError, match=error):
        model.inspect()


def test_inference_rejects_invalid_values_after_valid_probe(onnx_model):
    model = onnx_model("custom_beats", lambda features: 1.5 if features.any() else 0.25)
    assert model.inspect()["tensor_names"]["beat"] == "custom_beats"
    audio = AudioBuffer(np.full(4410, 0.25, dtype=np.float32), 44100)
    with pytest.raises(ValueError, match="beat must contain probabilities"):
        model.analyze(audio)


def test_valid_onnx_outputs_cover_the_window_overlap(onnx_model):
    model = onnx_model("custom_beats", lambda _: 0.25)
    audio = AudioBuffer(np.full(41000, 0.25, dtype=np.float32), 1000)
    observations = model.analyze(audio)
    assert observations.frame_count == 4101
    assert observations.duration_seconds == 41
    np.testing.assert_array_equal(observations.beat_probability, np.full(4101, 0.25))
    np.testing.assert_array_equal(observations.tempo_values_bpm, np.arange(251))
    np.testing.assert_array_equal(observations.meter_values, np.arange(13))
