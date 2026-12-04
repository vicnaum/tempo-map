from itertools import pairwise

import pytest

from tempo_map.metrics import compare_maps
from tempo_map.result import BeatEvent, TempoMap


def _map(events):
    beats = tuple(BeatEvent(t, None, None, False, 1, source) for t, source in events)
    return TempoMap(5, beats=beats)


def test_compare_matches_once_and_accounts_for_coverage_and_provenance():
    truth = _map([(1, "observed"), (1.5, "observed"), (2, "observed")])
    actual = _map(
        [
            (0.5, "observed"),
            (0.98, "observed"),
            (1.02, "observed"),
            (1.51, "observed"),
            (2, "extrapolated"),
            (4, "extrapolated"),
        ]
    )
    score = compare_maps(truth, actual, start=0.9, end=2, tolerance_ms=70)
    assert score["beats"]["matched"] == 2
    assert score["beats"]["f1"] == pytest.approx(2 / 3)
    assert score["counts"]["estimate_outside_coverage"] == 2
    assert score["counts"]["extrapolated_inside_coverage"] == 1
    assert score["counts"]["extrapolated_outside_coverage"] == 1
    assert score["beats"]["longest_matched_run_fraction"] == pytest.approx(1 / 3)


def test_extrapolated_reference_beat_is_not_ground_truth():
    annotated = _map([(1, "observed"), (1.5, "observed"), (2, "extrapolated")])
    score = compare_maps(annotated, annotated)
    assert score["beats"]["recall"] == 1
    assert score["counts"]["reference_extrapolated_inside_coverage"] == 1


def test_decimal_timestamp_at_matching_tolerance_is_inclusive():
    annotated = _map([(1, "observed")])
    estimate = _map([(1.07, "observed")])
    assert compare_maps(annotated, estimate, tolerance_ms=70)["beats"]["matched"] == 1


def _tempo_map(times, *, sources=None):
    bpms = [60 / (b - a) for a, b in pairwise(times)] + [None]
    return TempoMap(
        5,
        beats=tuple(
            BeatEvent(time, bpm, None, False, 1, source)
            for time, bpm, source in zip(
                times, bpms, sources or ["observed"] * len(times), strict=True
            )
        ),
    )


@pytest.mark.parametrize(("reference_tail", "estimated_tail"), [(2, 2.5), (2.5, 2)])
def test_tempo_excludes_intervals_ending_outside_coverage(reference_tail, estimated_tail):
    reference = _tempo_map([0.5, 1, 1.5, reference_tail])
    estimate = _tempo_map([0.5, 1, 1.5, estimated_tail])
    score = compare_maps(reference, estimate, start=0.5, end=1.5)

    assert score["beats"]["f1"] == 1
    assert score["tempo"]["matched_intervals"] == 2
    assert score["tempo"]["within_four_percent"] == 1
    assert score["tempo"]["octave_errors"] == 0


def test_tempo_does_not_span_an_intervening_extrapolated_beat():
    reference = _tempo_map([1, 1.5, 2])
    estimate = _tempo_map(
        [1, 1.25, 1.5, 2],
        sources=["observed", "extrapolated", "inferred", "hint"],
    )
    score = compare_maps(reference, estimate)

    assert score["beats"]["f1"] == 1
    assert score["tempo"]["matched_intervals"] == 1
    assert score["tempo"]["octave_errors"] == 0


def test_tempo_still_measures_covered_octave_errors():
    reference = _tempo_map([0.5, 1, 1.5])
    estimate = _tempo_map([0.5, 0.75, 1, 1.25, 1.5])
    score = compare_maps(reference, estimate)

    assert score["tempo"]["matched_intervals"] == 2
    assert score["tempo"]["octave_errors"] == 2
