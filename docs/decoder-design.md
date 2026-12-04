# Decoder Design

## Direct

The direct decoder prefers the model's event timestamps for each stream.
For dense output it uses local maxima and three-frame sub-frame refinement.
Events without activation scores have confidence 1 as a presence marker.
Downbeat spacing can establish beats per bar. The denominator stays unknown
until supplied by an editor or exporter. A missed downbeat can look like a
longer bar in the direct result.

## Structured

The structured decoder searches a bounded set of candidates with a
beam-pruned dynamic program. Its state carries the last event, the period
to that event, meter, bar phase, accumulated score, and predecessor.
The decoder scores local beat and downbeat evidence, optional tempo and
meter posteriors, skipped peaks, period transitions, inserted beats, and
meter changes. Locked hints are mandatory within the analysis range.
The supported tempo and meter ranges and scoring weights appear in the
resolved JSON decoder configuration. A lock between established beats can
change the selected subdivision. If the locks rule out every valid path,
the decoder returns an empty grid with a warning.

The decoder proposes missing beats only between anchors that support the
same subdivision. It decodes separated blocks independently when there is
a gap longer than the slowest allowed interval. The per-beat curve retains
a gap's full elapsed time. If a selected path omits a section with sustained
beat evidence, the decoder tries that section on its own. Sustained local
meter evidence can enter the search even when the meter occurs only briefly.
The default continuity limit can choose a different subdivision at abrupt tempo
changes above roughly a 1.43× ratio. Adaptive mode permits larger steps when
supported by the evidence.

## Adaptive

Adaptive mode uses the same candidates and path search. Local tempo
evidence changes how strongly it favors a consistent period. A competing
interval hypothesis can retain a place in the beam during octave
ambiguity. Repeated, consistent downbeat spacing can penalize a period
whose implied bar would be half or double as long.
Consistent downbeat spacing can add a candidate meter when the tempo head
supports the implied beat interval, even if the meter head favors another meter.
If the model's tempo or meter probabilities suppress most strong onsets in a
section, adaptive retries with the beat and downbeat evidence. It reports
the affected time range when that retry recovers more beats.
The decoder permits a larger tempo step when the new period has sustained
posterior support or a stable run of distinct onsets supports it.

Each structured segment reports path-score margin, a monotonic transform
of that margin, a competing tempo when present, and per-event phase,
tempo, and meter evidence. Tempo confidence derived from a posterior uses
normalized concentration. These values are uncalibrated. A segment's
arrays cover decoded path events before head or tail extrapolation.

## Fade policies and tempo view

`performance` ends at selected evidence. `bounded-grid` extends a stable
grid by up to two beats and 1.5 seconds per edge with default settings.
`grid` continues a stable grid to the selected boundaries. Grid extension
is explicitly marked `extrapolated` and its confidence decays every beat.
A predicted pickup just before sample zero can snap to zero. Generated
tail events stop before the physical end of the audio.

The canonical tempo map keeps an interval per adjacent beat pair.
`simplify_tempo` fits an optional piecewise-constant view while preserving
hints, meter changes, structured-block edges, and large tempo steps.
Its tolerance is measured in beat-time error, and the original map
remains the editable source.
Explicit protected times must match a beat within the canonical timestamp
tolerance.
