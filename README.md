# Tempo Map

Generate an editable beat grid and tempo map from local audio on macOS and
Windows. The CLI writes versioned JSON, MIDI tempo and meter tracks, and
sample-aligned WAV click tracks.

## Install

Use Python 3.11 or later in a virtual environment. The model integrations are
tested on Python 3.11 and 3.12. From the project directory:

```sh
python -m pip install '.[beat-this,midi]'
```

The optional `onnx` extra enables the local ONNX adapter. For development
and all model-free tests, install `.[dev,midi]`. Add `beat-this` and `onnx` for
runtime tests.

## Analyze and export

```sh
tempo-map analyze song.wav --output song.json
tempo-map analyze song.flac --model small0 --offline --decoder structured
tempo-map analyze song.mp3 --mode dense --decoder adaptive --output adaptive.json
tempo-map export-midi song.json song.mid --clicks
tempo-map render-click song.json song-click.wav --sample-rate 48000
tempo-map compare reference.json song.json --tolerance-ms 70
```

The default backend is Beat This `small0` on CPU, and the default decoder is
`direct`. Beat This can load `final0` or an explicit local checkpoint. On the
first use of a named checkpoint, the adapter downloads it to the Torch Hub
cache. Use `--offline` to require a cached or explicit local file. Analysis
supports WAV, FLAC, and MP3 through SoundFile.

| Decoder | Behavior | CLI fade default |
| --- | --- | --- |
| `direct` | Uses detector events or local activation peaks | `performance` |
| `structured` | Uses a structured search over intervals, meter, and bar phase | `bounded-grid` |
| `adaptive` | Adds context-dependent continuity and competing tempo hypotheses | `bounded-grid` |

Choose `--fade-policy performance` to follow the evidence, `bounded-grid`
to extend a confident grid briefly, or `grid` to extend to the requested
range. Grid policies apply to the structured decoders. Use
`--relevant-start` and `--relevant-end` to set the analysis range in seconds.
Use `--save-observations FILE.npz` to keep model evidence for debugging.
A silent input writes a diagnostic NPZ that records why inference was skipped.

Pass a JSON array with `--hints`. A locked hint gives the decoder an exact
time. The `--meter` option supplies an optional structured-decoder prior.

```json
[
  { "time_seconds": 0.62, "kind": "downbeat", "locked": true },
  { "time_seconds": 1.22, "kind": "beat", "strength": 0.7 }
]
```

## Use a local ONNX model

```sh
python -m pip install '.[onnx]'
tempo-map inspect-model --model model.onnx
tempo-map analyze song.wav --backend onnx-local --model model.onnx --decoder structured
```

Supply a self-contained ONNX file with the following float32 tensors:

| Default name | Shape | Meaning |
| --- | --- | --- |
| `features` | `(1, 4096, 131)` | 128 normalized log-mel bands and three conditioning channels, at 100 frames per second |
| `beat` | `(1, 4096, 1)` | Beat probability |
| `downbeat` | `(1, 4096, 1)` | Downbeat probability |
| `non_downbeat` | `(1, 4096, 1)` | Non-downbeat beat probability |
| `tempo` | `(1, 4096, 251)` | Probabilities indexed by BPM, 0 through 250 |
| `meter` | `(1, 4096, 13)` | Probabilities indexed by beats per bar, 0 through 12 |

Class 0 is a sentinel on both categorical axes. Local ONNX analysis runs offline.
An optional
`--model-layout config.json` can set `tensor_names`, `aggregation`, and
`hint_channels`. All three conditioning channels default to zero. With a
mapping, one channel carries beat hints and one carries downbeat hints. The
unused channel stays zero. Decoder hints work without model conditioning.

## Library and tests

`tempo_map.analysis.analyze` accepts an `AudioBuffer` and a model adapter.
Use `tempo_map.audio.load_audio` to read a file. The model emits
`RhythmObservations`, and the decoder returns a `TempoMap`.
`tempo_map.tempo_curve.simplify_tempo` produces an optional view with a
specified beat-timing error budget.

```sh
python -m pip install '.[dev,midi]'
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

Set `TEMPO_MAP_BEAT_THIS_CHECKPOINT` to an existing checkpoint and run
`python -m pytest tests/integration` to exercise the neural backend.
See the Windows guide for PowerShell installation and test commands.
[Windows setup](docs/windows.md)

See the [architecture](docs/architecture.md), the [decoder design](docs/decoder-design.md),
the [JSON format](docs/tempo-map-format.md), and the [benchmark method](docs/benchmark-method.md).

The source archive includes the tests and benchmark.
