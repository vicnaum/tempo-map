# Benchmark Method

`scripts/benchmark.py` runs each selected decoder against the same model
observations. Choose an offline named checkpoint or specify an explicit
checkpoint, a source audio file, and a canonical annotation JSON file.

```sh
python scripts/benchmark.py song.wav reference.json \
  --mode dense --model small0 --repeat 3 --fade-policy performance \
  --coverage-start 2 --coverage-end 30 --output report.json
```

Use the known annotation interval as the coverage range. The script uses
the reference map's range when overrides are omitted. It scores beats and
downbeats with one-to-one matching and reports the nearest timing errors,
the longest consecutive one-to-one match, tempo and octave errors, meter,
and bar phase. Counts outside coverage and extrapolated events have their
own fields. The default policies match the analysis CLI. Use
`--fade-policy performance` for an evidence-only comparison across modes,
or select the structured decoders to benchmark a grid policy.
Timing scores exclude extrapolated events, and tempo scores require both
endpoints of each original interval to be inside annotation coverage. Cold model load appears
only on the first repetition. Peak memory is the process high-water mark
and is cumulative across repetitions.

## Test fixtures

The synthetic tests cover missing beats, fade continuation, bar phase,
octave ambiguity, and steady, ramped, and stepped tempo. For audio benchmarks,
record the model and decoder settings, reference coverage, and matching
tolerance alongside each score.
