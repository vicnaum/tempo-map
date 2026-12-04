import json

import numpy as np
import pytest

from tempo_map.analysis import analyze
from tempo_map.audio import AudioBuffer
from tempo_map.exporters.json_export import dumps, loads, read_json, write_json
from tempo_map.models.fake import FakeEventModel
from tempo_map.result import TempoMap


@pytest.mark.parametrize("silent", [True, False])
def test_canonical_json_round_trips_byte_for_byte(silent, tmp_path):
    audio = AudioBuffer(np.full((300, 2), 0.0 if silent else 0.5), 100)
    result = analyze(audio, model=FakeEventModel([0.25, 0.75, 1.25, 1.75, 2.25], [0.25, 2.25]))
    path = tmp_path / "result.json"

    write_json(result, path)
    assert read_json(path) == result
    assert dumps(loads(dumps(result))) == dumps(result)
    payload = json.loads(path.read_bytes())
    assert payload["schema"] == "tempo-map/v1"
    assert payload["audio"] == {"duration_seconds": 3.0, "sample_rate": 100, "channels": 2}
    assert payload["analysis"]["decoder"] == "direct"
    if not silent:
        assert payload["beats"][0]["time"] == 0.25
        assert payload["beats"][0]["downbeat"] is True
        assert payload["tempo_nodes"][0]["bpm"] == 120.0


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("tempo-map/v1", "tempo-map/v2", "schema"),
        ('"duration_seconds": 2.0', '"duration_seconds": NaN', "NaN"),
        ('"beats": []', '"beats": null', "beats"),
        ('"beats": []', '"beats": [], "beats": []', "duplicate"),
    ],
)
def test_json_rejects_invalid_documents(old, new, message):
    source = dumps(TempoMap(2.0))
    with pytest.raises(ValueError, match=message):
        loads(source.replace(old, new))


def test_json_rejects_conflicting_timestamp_aliases():
    result = analyze(AudioBuffer(np.ones(100), 100), model=FakeEventModel([0.25]))
    payload = json.loads(dumps(result))
    payload["beats"][0]["time_seconds"] = 0.75
    with pytest.raises(ValueError, match="BeatEvent"):
        loads(json.dumps(payload))


@pytest.mark.parametrize("section", [None, "audio", "relevant_range"])
def test_json_rejects_unsupported_fields_instead_of_discarding_them(section):
    payload = json.loads(dumps(TempoMap(2.0)))
    target = payload if section is None else payload[section]
    target["manual_label"] = "reference"
    with pytest.raises(ValueError, match="manual_label"):
        loads(json.dumps(payload))
