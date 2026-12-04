"""Deterministic serialization for the tempo-map/v1 schema."""

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from ..result import BeatEvent, MeterChange, TempoMap, TempoNode
from ._files import atomic_file

SCHEMA = "tempo-map/v1"


def _event_fields(event: BeatEvent | MeterChange | TempoNode) -> dict:
    fields = asdict(event)
    fields["time"] = fields.pop("time_seconds")
    if isinstance(event, BeatEvent):
        fields["downbeat"] = fields.pop("is_downbeat")
    return fields


def _json_default(value: object) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def dumps(result: TempoMap) -> str:
    payload = {
        "schema": SCHEMA,
        "audio": {
            "duration_seconds": result.duration_seconds,
            "sample_rate": result.audio_sample_rate,
            "channels": result.audio_channels,
        },
        "analysis": result.analysis,
        "beats": [_event_fields(beat) for beat in result.beats],
        "tempo_nodes": [_event_fields(node) for node in result.tempo_nodes],
        "meter_changes": [_event_fields(change) for change in result.meter_changes],
        "relevant_range": {
            "start": result.relevant_start_seconds,
            "end": result.relevant_end_seconds,
        },
        "warnings": result.warnings,
        "metadata": result.metadata,
    }
    return (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        + "\n"
    )


def _reject_constant(token: str) -> None:
    raise ValueError(f"{token} is not a finite JSON number")


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"JSON contains a duplicate key {key!r}")
        result[key] = value
    return result


def _object(value: object, name: str, keys: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    if keys is not None and (unexpected := value.keys() - keys):
        raise ValueError(f"Unknown fields in {name}: {', '.join(sorted(unexpected))}")
    return value


def _array(value: object, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array")
    return value


def _parse_event(value: object, event_type: type[BeatEvent | TempoNode | MeterChange]):
    name = event_type.__name__
    fields = _object(value, name).copy()
    if "time_seconds" in fields or (event_type is BeatEvent and "is_downbeat" in fields):
        raise ValueError(f"{name} must use the canonical JSON field names")
    try:
        # Keep JSON key aliases at the serialization boundary.
        fields["time_seconds"] = fields.pop("time")
        if event_type is BeatEvent:
            fields["is_downbeat"] = fields.pop("downbeat")
        return event_type(**fields)
    except (TypeError, KeyError) as error:
        raise ValueError(f"Invalid fields for {name}: {error}") from error


def loads(source: str | bytes) -> TempoMap:
    payload = _object(
        json.loads(source, object_pairs_hook=_unique_object, parse_constant=_reject_constant),
        "tempo map",
        {
            "schema",
            "audio",
            "analysis",
            "beats",
            "tempo_nodes",
            "meter_changes",
            "relevant_range",
            "warnings",
            "metadata",
        },
    )
    schema = payload.get("schema")
    if schema != SCHEMA:
        raise ValueError(f"Unsupported tempo map schema {schema!r}. Expected {SCHEMA}")
    try:
        audio = _object(payload["audio"], "audio", {"duration_seconds", "sample_rate", "channels"})
        relevant_range = _object(payload["relevant_range"], "relevant_range", {"start", "end"})
        beats = _array(payload["beats"], "beats")
        tempo_nodes = _array(payload["tempo_nodes"], "tempo_nodes")
        meter_changes = _array(payload["meter_changes"], "meter_changes")
        return TempoMap(
            audio["duration_seconds"],
            beats=tuple(_parse_event(beat, BeatEvent) for beat in beats),
            tempo_nodes=tuple(_parse_event(node, TempoNode) for node in tempo_nodes),
            meter_changes=tuple(_parse_event(change, MeterChange) for change in meter_changes),
            relevant_start_seconds=relevant_range["start"],
            relevant_end_seconds=relevant_range["end"],
            warnings=tuple(_array(payload["warnings"], "warnings")),
            audio_sample_rate=audio["sample_rate"],
            audio_channels=audio["channels"],
            analysis=_object(payload["analysis"], "analysis"),
            metadata=_object(payload["metadata"], "metadata"),
        )
    except KeyError as error:
        raise ValueError(f"Missing tempo map field {error.args[0]!r}") from error


def read_json(path: str | Path) -> TempoMap:
    return loads(Path(path).read_bytes())


def write_json(result: TempoMap, path: str | Path) -> None:
    source = dumps(result).encode("utf-8")
    with atomic_file(path) as file:
        file.write(source)
