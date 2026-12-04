"""Adapter features declared before inference."""

from enum import Flag, auto


class ModelCapability(Flag):
    BEAT_DENSE = auto()
    DOWNBEAT_DENSE = auto()
    NON_DOWNBEAT_DENSE = auto()
    TEMPO_DENSE = auto()
    METER_DENSE = auto()
    EVENT_BEATS = auto()
    EVENT_DOWNBEATS = auto()
    BEAT_HINTS = auto()
    DOWNBEAT_HINTS = auto()
