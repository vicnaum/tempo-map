import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tempo_map.cli import main
from tempo_map.exporters.json_export import read_json, write_json
from tempo_map.models.fake import FakeEventModel
from tempo_map.result import TempoMap


def test_analyze_cli_loads_hints_and_saves_a_map(tmp_path, monkeypatch, capsys):
    import tempo_map.cli as cli

    audio = tmp_path / "click.wav"
    sf.write(audio, [0.25] * 1000, 1000)
    hints = tmp_path / "hints.json"
    hints.write_text(json.dumps([{"time_seconds": 0.7, "kind": "downbeat", "locked": True}]))
    output = tmp_path / "map.json"
    observed = tmp_path / "obs.npz"
    monkeypatch.setattr(cli, "_make_backend", lambda args, timing: FakeEventModel([0.2, 0.68]))

    assert (
        main(
            [
                "analyze",
                str(audio),
                "--output",
                str(output),
                "--hints",
                str(hints),
                "--save-observations",
                str(observed),
            ]
        )
        == 0
    )
    with np.load(observed, allow_pickle=False) as snapshot:
        assert snapshot["event_beats_seconds"].tolist() == [0.2, 0.68]
    result = read_json(output)
    assert [beat.time_seconds for beat in result.beats] == [0.2, 0.7]
    assert "2 beats, 1 downbeats" in capsys.readouterr().out


def test_cli_explains_missing_checkpoint(tmp_path, capsys):
    audio = tmp_path / "audio.wav"
    sf.write(audio, [0.25] * 1000, 1000)
    assert main(["analyze", str(audio), "--model", str(tmp_path / "missing.ckpt")]) == 2
    assert "checkpoint" in capsys.readouterr().err
    assert not audio.with_suffix(".tempo-map.json").exists()


@pytest.mark.parametrize("corrupt", [False, True])
def test_cli_explains_audio_read_errors(tmp_path, capsys, corrupt):
    audio = tmp_path / "audio.wav"
    if corrupt:
        audio.write_bytes(b"not a WAV file")
    assert main(["analyze", str(audio)]) == 2
    diagnostic = capsys.readouterr().err
    assert diagnostic.startswith("tempo-map:") and audio.name in diagnostic
    assert not audio.with_suffix(".tempo-map.json").exists()


def test_click_cli_rejects_sample_rate_outside_wav_range(tmp_path, capsys):
    source = tmp_path / "map.json"
    output = tmp_path / "click.wav"
    write_json(TempoMap(0), source)
    assert main(["render-click", str(source), str(output), "--sample-rate", "5000000000"]) == 2
    assert not output.exists()
    assert "PCM WAV limit" in capsys.readouterr().err


def test_cli_refuses_to_replace_source_audio(tmp_path, capsys):
    audio = tmp_path / "keep.wav"
    sf.write(audio, [0.25] * 1000, 1000)
    data = audio.read_bytes()
    assert main(["analyze", str(audio), "--output", str(audio)]) == 2
    assert "distinct" in capsys.readouterr().err
    assert audio.read_bytes() == data


@pytest.mark.parametrize("destination", ["--output", "--save-observations"])
@pytest.mark.parametrize("cache", ["torch-home", "xdg", "runtime"])
def test_silent_cli_protects_named_checkpoint(tmp_path, monkeypatch, capsys, destination, cache):
    audio = tmp_path / "silence.wav"
    sf.write(audio, np.zeros(4410), 44100)

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "torch.hub", raising=False)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch-home"))
    if cache == "torch-home":
        hub = tmp_path / "torch-home" / "hub"
    elif cache == "xdg":
        monkeypatch.delenv("TORCH_HOME")
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
        hub = tmp_path / "cache" / "torch" / "hub"
    else:
        hub = tmp_path / "runtime-hub"
        monkeypatch.setitem(sys.modules, "torch.hub", SimpleNamespace(get_dir=lambda: str(hub)))

    model_args = ["--model", "final0"] if cache == "runtime" else []
    model_name = "final0" if model_args else "small0"
    checkpoint = hub / "checkpoints" / f"beat_this-{model_name}.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")

    assert main(["analyze", str(audio), *model_args, destination, str(checkpoint)]) == 2
    assert "distinct" in capsys.readouterr().err
    assert checkpoint.read_bytes() == b"checkpoint"
    assert not audio.with_suffix(".tempo-map.json").exists()


def test_silent_cli_replaces_stale_observations_with_skip_snapshot(tmp_path, monkeypatch):
    audio = tmp_path / "silence.wav"
    sf.write(audio, np.zeros(4410), 44100)
    observed = tmp_path / "evidence.npz"
    np.savez_compressed(observed, beat_probability=np.array([0.75], dtype=np.float32))
    for module in ("torch", "beat_this", "onnxruntime"):
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.delitem(sys.modules, "torch.hub", raising=False)

    assert main(["analyze", str(audio), "--save-observations", str(observed)]) == 0
    with np.load(observed, allow_pickle=False) as snapshot:
        assert snapshot.files == ["metadata_json"]
        record = json.loads(snapshot["metadata_json"].item())
    assert record["metadata"]["inference_skipped"] == "silence"
    assert record["backend_name"] == "beat-this"
    assert record["duration_seconds"] == 0.1
    assert record["frame_count"] == 0
    assert read_json(audio.with_suffix(".tempo-map.json")).beats == ()
