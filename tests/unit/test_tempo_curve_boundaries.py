import pytest

from tempo_map._validation import TIME_TOLERANCE_SECONDS
from tempo_map.result import BeatEvent, MeterChange, TempoMap
from tempo_map.tempo_curve import simplify_tempo


def _map(times, *, meter_changes=()):
    return TempoMap(
        3,
        beats=tuple(BeatEvent(t, None, None, False, 1, "observed") for t in times),
        meter_changes=meter_changes,
    )


@pytest.mark.parametrize("times", [(), (0.5,), (0.0, 0.5, 1.015, 1.53, 2.045)])
def test_simplifying_rejects_an_off_beat_protected_boundary(times):
    with pytest.raises(ValueError, match="align with a beat"):
        simplify_tempo(_map(times), tolerance_ms=50, protected_times=[0.8])


def test_protected_boundary_snaps_to_the_canonical_beat():
    result = _map([0.0, 0.5, 1.015, 1.53, 2.045])
    simplified = simplify_tempo(
        result, tolerance_ms=50, protected_times=[1.015 + TIME_TOLERANCE_SECONDS / 2]
    )

    assert [node.time_seconds for node in simplified.nodes] == [0.0, 1.015]
    assert simplified.beat_times[2] == 1.015


def test_meter_change_within_timestamp_tolerance_preserves_its_beat():
    result = _map(
        [0.0, 0.5, 1.015, 1.53, 2.045],
        meter_changes=(MeterChange(1.015 + TIME_TOLERANCE_SECONDS / 2, 4),),
    )
    simplified = simplify_tempo(result, tolerance_ms=50)

    assert [node.time_seconds for node in simplified.nodes] == [0.0, 1.015]
