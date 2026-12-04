# Rhythm Observations

An adapter returns `RhythmObservations` with its backend and model identifiers,
original audio duration, frame rate, frame count, and optional streams.

| Stream | Shape and timebase |
| --- | --- |
| Beat, downbeat, non-downbeat probability | `(frame_count,)` |
| Tempo or meter evidence | `(frame_count, classes)` with a one-dimensional axis of unique class values |
| Beat and downbeat events | Independently sorted one-dimensional times in seconds |
| Valid frame mask | Boolean `(frame_count,)`. Omit when all frame centers are valid |

Frame zero is centered at time zero. Frame index `i` represents
`i / frame_rate_hz`. A valid frame center can land at the audio endpoint.
Masked frames can represent padding beyond the endpoint or unknown evidence
inside the track. Event-only adapters can use a zero frame count. Event arrays
may be empty. An empty array indicates available evidence with zero events,
while `None` indicates an unavailable stream.

Adapters normalize raw logits to probabilities before construction. The
common contract checks shape, finiteness, and the interval `[0, 1]`. Adapters
with categorical posteriors can enforce the sum-to-one property of their own
heads. The class axes may include a sentinel zero class. Arrays are copied into
read-only snapshots. Metadata accepts JSON objects, arrays, and scalar values.

Declare supported streams and conditioning kinds in `ModelCapability`.
Public timestamps use seconds, so adapters handle resampling and frontend timing
internally. The decoder accepts model-independent beat and downbeat hints.
A strength in `(0, 1]` expresses support, and a locked hint supplies an exact
time. The same kind can be sent to a conditioning model and the decoder.
