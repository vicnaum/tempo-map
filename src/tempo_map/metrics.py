"""One-to-one timing metrics with explicit annotation coverage."""

from bisect import bisect_right
from collections import Counter
from itertools import pairwise
from math import log2

import numpy as np

from ._validation import positive
from .result import BeatEvent, TempoMap, resolve_range


def _match(reference: np.ndarray, estimate: np.ndarray, tolerance: float) -> list[tuple[int, int]]:
    i = j = 0
    matches = []
    tolerance += 1e-12
    while i < len(reference) and j < len(estimate):
        difference = estimate[j] - reference[i]
        if difference < -tolerance:
            j += 1
        elif difference > tolerance:
            i += 1
        else:
            matches.append((i, j))
            i += 1
            j += 1
    return matches


def _time_score(
    reference: list[BeatEvent],
    estimate: list[BeatEvent],
    tolerance: float,
) -> tuple[dict, list[tuple[int, int]]]:
    real = np.asarray([beat.time_seconds for beat in reference])
    found = np.asarray([beat.time_seconds for beat in estimate])
    matches = _match(real, found, tolerance)
    precision = len(matches) / len(found) if len(found) else 0.0
    recall = len(matches) / len(real) if len(real) else 0.0
    f1 = 2 * len(matches) / (len(real) + len(found)) if len(real) + len(found) else None
    longest = current = int(bool(matches))
    for (a, b), (c, d) in pairwise(matches):
        current = current + 1 if c == a + 1 and d == b + 1 else 1
        longest = max(longest, current)

    errors = None
    if len(real) and len(found):
        index = np.searchsorted(found, real)
        nearest = (
            np.minimum(
                np.abs(real - found[np.maximum(0, index - 1)]),
                np.abs(real - found[np.minimum(index, len(found) - 1)]),
            )
            * 1000
        )
        errors = {
            "median": float(np.median(nearest)),
            "p95": float(np.quantile(nearest, 0.95)),
            "max": float(nearest.max()),
        }
    return {
        "reference": len(real),
        "estimated": len(found),
        "matched": len(matches),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "longest_matched_run_fraction": longest / len(real) if len(real) else None,
        "nearest_event_error_ms": errors,
    }, matches


def _meters_at(tempo_map: TempoMap, events: list[BeatEvent]) -> list[int | None]:
    changes = [change.time_seconds for change in tempo_map.meter_changes]
    meters = [None, *(change.beats_per_bar for change in tempo_map.meter_changes)]
    return [meters[bisect_right(changes, event.time_seconds)] for event in events]


def _eligible_bpms(
    tempo_map: TempoMap, start: float, end: float, *, exclude_extrapolated: bool = False
) -> dict[float, float]:
    # Keep the original adjacency so a filtered beat cannot create a new interval.
    return {
        a.time_seconds: a.bpm_to_next
        for a, b in pairwise(tempo_map.beats)
        if start <= a.time_seconds
        and b.time_seconds <= end
        and a.bpm_to_next is not None
        and (not exclude_extrapolated or "extrapolated" not in (a.source, b.source))
    }


def compare_maps(
    reference: TempoMap,
    estimate: TempoMap,
    *,
    start: float | None = None,
    end: float | None = None,
    tolerance_ms: float = 70.0,
) -> dict:
    """Compare final maps and count extrapolated estimates separately.

    Tempo scores use published BPM at matched interval starts. Both endpoints
    of each original interval must be covered, and estimated endpoints must
    come from eligible sources.
    """
    if start is None:
        start = reference.relevant_start_seconds
    if end is None:
        end = reference.relevant_end_seconds
    start, end = resolve_range(reference.duration_seconds, start, end)
    tolerance = positive(tolerance_ms, "tolerance_ms") / 1000
    reference_in_range = [beat for beat in reference.beats if start <= beat.time_seconds <= end]
    real = [beat for beat in reference_in_range if beat.source != "extrapolated"]
    in_range = [beat for beat in estimate.beats if start <= beat.time_seconds <= end]
    estimated = [beat for beat in in_range if beat.source != "extrapolated"]
    evidence_counts = Counter(beat.source for beat in estimate.beats)
    beat_scores, matches = _time_score(real, estimated, tolerance)
    downbeat_scores, _ = _time_score(
        [beat for beat in real if beat.is_downbeat],
        [beat for beat in estimated if beat.is_downbeat],
        tolerance,
    )

    truth_meter = _meters_at(reference, real)
    found_meter = _meters_at(estimate, estimated)
    meter_comparisons = [
        truth_meter[i] == found_meter[j] for i, j in matches if truth_meter[i] is not None
    ]
    phase_comparisons = [
        real[i].beat_in_bar == estimated[j].beat_in_bar
        for i, j in matches
        if real[i].beat_in_bar is not None
    ]
    truth_bpms = _eligible_bpms(reference, start, end, exclude_extrapolated=True)
    found_bpms = _eligible_bpms(estimate, start, end, exclude_extrapolated=True)
    matched_times = ((real[i].time_seconds, estimated[j].time_seconds) for i, j in matches)
    bpm_pairs = [
        (truth_bpms[a], found_bpms[b])
        for a, b in matched_times
        if a in truth_bpms and b in found_bpms
    ]
    octave_tolerance = log2(1.05)
    return {
        "coverage": {"start": start, "end": end},
        "tolerance_ms": tolerance_ms,
        "beats": beat_scores,
        "downbeats": downbeat_scores,
        "counts": {
            "estimate_outside_coverage": len(estimate.beats) - len(in_range),
            "reference_outside_coverage": len(reference.beats) - len(reference_in_range),
            "reference_extrapolated_inside_coverage": len(reference_in_range) - len(real),
            "extrapolated_inside_coverage": len(in_range) - len(estimated),
            "extrapolated_outside_coverage": evidence_counts["extrapolated"]
            - (len(in_range) - len(estimated)),
            "estimate_sources": dict(evidence_counts),
        },
        "meter_accuracy": sum(meter_comparisons) / len(meter_comparisons)
        if meter_comparisons
        else None,
        "bar_phase_accuracy": sum(phase_comparisons) / len(phase_comparisons)
        if phase_comparisons
        else None,
        "tempo": {
            "matched_intervals": len(bpm_pairs),
            "median_absolute_error_bpm": float(np.median([abs(a - b) for a, b in bpm_pairs]))
            if bpm_pairs
            else None,
            "within_four_percent": sum(abs(b / a - 1) <= 0.04 for a, b in bpm_pairs)
            / len(bpm_pairs)
            if bpm_pairs
            else None,
            "octave_errors": sum(
                abs(abs(log2(b / a)) - 1) <= octave_tolerance for a, b in bpm_pairs
            ),
        },
    }
