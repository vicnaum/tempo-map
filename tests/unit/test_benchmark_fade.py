import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tempo_map.decoders.direct import DirectDecoder
from tempo_map.exporters.json_export import write_json
from tempo_map.models.fake import FakeEventModel
from tempo_map.result import BeatEvent, TempoMap

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark.py"


@pytest.fixture
def benchmark(monkeypatch, tmp_path):
    class LocalModel(FakeEventModel):
        identifier = "scripted-v1"
        checkpoint_path = tmp_path / "fake.ckpt"

    model = LocalModel([0.5, 1.0, 1.5, 2.0])
    main = runpy.run_path(str(SCRIPT))["main"]
    monkeypatch.setitem(main.__globals__, "BeatThisModel", lambda *args, **kwargs: model)

    audio = tmp_path / "passage.wav"
    sf.write(audio, np.zeros(32000), 8000)
    reference = tmp_path / "reference.json"
    write_json(
        TempoMap(
            4,
            beats=tuple(
                BeatEvent(time, None, None, False, 1, "observed")
                for time in [0.5, 1.0, 1.5, 2.0, 2.5]
            ),
            relevant_start_seconds=0.5,
            relevant_end_seconds=2.5,
        ),
        reference,
    )

    def run(*options):
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(audio), str(reference), *options])
        main()

    return run


def test_benchmark_reports_fade_policy_and_extrapolation_for_mixed_defaults(benchmark, capsys):
    benchmark()
    results = json.loads(capsys.readouterr().out)["runs"][0]["decoders"]

    assert results["direct"]["fade_policy"] == "performance"
    assert results["direct"]["counts"]["extrapolated_inside_coverage"] == 0
    assert results["direct"]["counts"]["extrapolated_outside_coverage"] == 0
    for decoder in ("structured", "adaptive"):
        assert results[decoder]["fade_policy"] == "bounded-grid"
        assert results[decoder]["counts"]["extrapolated_inside_coverage"] == 1
        assert results[decoder]["counts"]["extrapolated_outside_coverage"] == 2
        assert results[decoder]["beats"]["recall"] == 0.8


@pytest.mark.parametrize(("policy", "outside"), [("performance", 0), ("grid", 3)])
def test_benchmark_honors_an_explicit_policy(benchmark, capsys, policy, outside):
    benchmark("--decoders", "adaptive", "--fade-policy", policy)
    result = json.loads(capsys.readouterr().out)["runs"][0]["decoders"]["adaptive"]

    assert result["fade_policy"] == policy
    assert result["counts"]["extrapolated_outside_coverage"] == outside


def test_benchmark_rejects_an_explicit_grid_policy_with_direct(benchmark, capsys):
    with pytest.raises(SystemExit) as error:
        benchmark("--fade-policy", "grid")

    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert "direct" in diagnostic
    assert "--fade-policy performance" in diagnostic
    assert "--decoders" in diagnostic


def test_benchmark_runs_each_requested_decoder_once(benchmark, monkeypatch, capsys):
    decode = DirectDecoder.decode
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(self.name)
        return decode(self, *args, **kwargs)

    monkeypatch.setattr(DirectDecoder, "decode", counted)
    benchmark("--decoders", "direct", "direct")
    result = json.loads(capsys.readouterr().out)
    assert list(result["runs"][0]["decoders"]) == ["direct"]
    assert calls == ["direct"]


def test_benchmark_output_cannot_overwrite_a_named_checkpoint(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch.hub", SimpleNamespace(get_dir=lambda: str(tmp_path)))
    destination = tmp_path / "checkpoints" / "beat_this-small0.ckpt"
    destination.parent.mkdir()
    destination.write_bytes(b"checkpoint")
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "missing.wav", "missing.json", "--output", str(destination)]
    )

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT))["main"]()
    assert error.value.code == 2
    assert "must use distinct paths" in capsys.readouterr().err
    assert destination.read_bytes() == b"checkpoint"
