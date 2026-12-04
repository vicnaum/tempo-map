"""Shared numeric and JSON validation for the public contracts."""

from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import TypeAlias

TIME_TOLERANCE_SECONDS = 1e-7

JSONValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | list["JSONValue"]
    | tuple["JSONValue", ...]
    | Mapping[str, "JSONValue"]
)


def real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def integer(value: int, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def nonnegative(value: float, name: str) -> float:
    value = real(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def positive(value: float, name: str) -> float:
    value = real(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def confidence(value: float, name: str = "confidence") -> float:
    value = real(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def freeze_json(value: JSONValue) -> JSONValue:
    if isinstance(value, Mapping):
        return freeze_mapping(value)
    if isinstance(value, (tuple, list)):
        return tuple(freeze_json(item) for item in value)
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("JSON metadata numbers must be finite")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError("Metadata must contain JSON values")


def freeze_mapping(values: Mapping[str, JSONValue]) -> Mapping[str, JSONValue]:
    if not isinstance(values, Mapping) or any(not isinstance(key, str) for key in values):
        raise ValueError("Metadata must be an object with string keys")
    return MappingProxyType({key: freeze_json(value) for key, value in values.items()})
