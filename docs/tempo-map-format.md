# Tempo Map JSON v1

The canonical format uses `"schema": "tempo-map/v1"`. Beat and tempo-node
timestamps use the `time` key, in seconds from the beginning of the audio.
Serialization uses sorted keys, UTF-8, and full floating-point precision.

| Top-level key | Contents |
| --- | --- |
| `audio` | `duration_seconds`, native `sample_rate`, and `channels`. Rate and channels may be null for observation-only decoding |
| `analysis` | Backend, model, decoder, fade policy, and frame rate on analyzed results. Model and frame rate are null when inference is skipped |
| `beats` | Ordered beats with `time`, `bpm_to_next`, `beat_in_bar`, `downbeat`, `confidence`, and `source` |
| `tempo_nodes` | Ordered step-tempo nodes with `time`, `bpm`, `confidence`, and `source` |
| `meter_changes` | Beat-aligned changes with `time`, `beats_per_bar`, and a nullable `denominator` |
| `relevant_range` | Inclusive `start` and `end`. Null bounds use the audio endpoints |
| `warnings` | Human-readable diagnostic strings |
| `metadata` | Additional reproducibility information, including resolved decoder parameters when used |

`bpm_to_next` is `60 / seconds_between_beats` on direct output. The last beat has
a null `bpm_to_next`. Each direct tempo node applies from its time until the next
node, or until the last beat for the final node. Downbeat is true at phase 1
where phase is known. A null meter denominator means that the beat grouping
alone did not establish the notated beat unit.
A structured section anchors its meter at its first downbeat when one is
present. A section after a gap can repeat the same signature to reset bar
phase. When a resumed downbeat closes a short bar across the gap, the map
records that bar's length. A pickup after a complete bar gets its own short bar.

Sources are `observed`, `inferred`, `hint`, and `extrapolated` for beats.
Dense observed confidence is the activation at the selected frame. Model
events without scores have confidence 1 as a presence marker. A hint can
raise confidence to its strength. Direct tempo confidence is the smaller
of the confidence values at the interval's endpoints. These are provenance
and evidence scores and are uncalibrated.

Structured decoders also report `path_segments` in metadata. Each entry
contains the modeled path's boundaries, score margin, competing BPM if
available, and arrays of phase, tempo, and meter evidence. The arrays follow
path order before extrapolation.

MIDI export uses the beat times to correct the clock as it writes each
interval. The default resolution is 960 PPQ. When the denominator is unknown
the exporter uses 4 as the MIDI denominator, or the value supplied with
`--meter-denominator`. WAV clicks start at the nearest sample to each beat.
The MIDI lead-in places the first beat on a quarter-note gridline. The tempo
track extends through the final beat, including when click notes are disabled.
