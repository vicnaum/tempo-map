"""Portable, pickle-free diagnostic snapshots of model observations."""

import json
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path

import numpy as np

from ..observations import RhythmObservations
from ..result import TempoMap
from ._files import atomic_file


def _json_default(value: Mapping) -> dict:
    return dict(value)


def write_observations(observations: RhythmObservations, path: str | Path) -> None:
    arrays = {}
    metadata = {}
    for field in fields(observations):
        value = getattr(observations, field.name)
        if isinstance(value, np.ndarray):
            arrays[field.name] = value
        elif value is not None:
            metadata[field.name] = value
    _write_snapshot(path, arrays, metadata)


def write_skipped_observations(result: TempoMap, path: str | Path) -> None:
    """Record that inference was skipped without inventing evidence arrays."""
    metadata = {
        "backend_name": result.analysis["backend"],
        "duration_seconds": result.duration_seconds,
        "frame_count": 0,
        "metadata": {"inference_skipped": result.metadata["inference_skipped"]},
    }
    _write_snapshot(path, {}, metadata)


def _write_snapshot(path: str | Path, arrays: dict[str, np.ndarray], metadata: Mapping) -> None:
    metadata_json = np.asarray(json.dumps(metadata, default=_json_default, sort_keys=True))
    with atomic_file(path) as file:
        np.savez_compressed(file, **arrays, metadata_json=metadata_json)
