# Tempo Map Architecture

`analysis.analyze` takes an `AudioBuffer`, a `RhythmModel`, and a `Decoder`.
It validates the requested range and hints before inference. It passes
conditioning hints to the adapter only when the adapter advertises support for
that kind of hint. The decoder receives the hints regardless of adapter
support.

```text
audio file → AudioBuffer → RhythmModel → RhythmObservations → Decoder → TempoMap → JSON
```

- **Audio** preserves native-rate PCM with shape `(samples, channels)`.
  Adapters choose their own frontend, downmix, and resampling.
- **Models** declare capabilities for their configured mode before inference.
  The orchestration layer checks that stream availability matches that
  declaration and that output uses the original audio duration.
- **Decoders** consume rhythm evidence and hints. They can support different
  fade policies and evidence requirements.
- **Exporters** consume the canonical result. They have no model dependencies.

## Model adapters

The installed product has a Beat This adapter and an optional ONNX
adapter that receives a local model file. Fake event and dense adapters verify
the public contracts without neural dependencies. Direct, structured,
and adaptive decoding share the observation interface.

## Direct decoder

The direct decoder prefers the model's event timestamps for each stream,
including an explicitly empty event stream. Otherwise it peak-picks valid
frames and refines strict interior maxima with a three-frame parabola.
Downbeat peaks or events attach to nearby beats within the configured match
tolerance. Unmatched downbeats appear in the warnings. The decoder uses
successive observed or hinted downbeats to infer the number of beats in a bar.

Locked hints replace a nearby event or add a new beat exactly at the requested
time. Unlocked hints can support or accent a nearby beat. Every affected beat
has source `hint`. The output stays within the requested range, including its
endpoints, and meter inference uses the events retained in that range.
`performance` is the fade policy supported by this decoder. Exact digital
silence and zero-length audio return an empty result before inference.
