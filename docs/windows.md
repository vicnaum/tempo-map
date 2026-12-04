# Windows Setup

Use 64-bit Python 3.12 or 3.11. In PowerShell from the checkout:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install '.[beat-this,onnx,midi]'
.\.venv\Scripts\tempo-map.exe analyze C:\Music\song.wav --output song.json
.\.venv\Scripts\tempo-map.exe export-midi song.json song.mid --clicks
.\.venv\Scripts\tempo-map.exe render-click song.json song-click.wav
```

Install the same extras from a built wheel by replacing the dot in the
installation argument with its wheel path. For example, use
`'tempo_map-0.1.3-py3-none-any.whl[beat-this,onnx,midi]'`.

For an offline run, use `--offline` after populating the Torch cache,
or supply a checkpoint with `--model C:\Models\small0.ckpt`. The
ONNX backend always uses an explicit model file.

## Verify

Install `.[dev,midi]` and run `.\.venv\Scripts\python.exe -m pytest`
from the source directory. For the integration tests, add `[beat-this]` to
the installed extras, then run:

```powershell
$env:TEMPO_MAP_BEAT_THIS_CHECKPOINT = 'C:\Models\small0.ckpt'
.\.venv\Scripts\python.exe -m pytest tests/integration
```

The benchmark script reports timing, CPU time, and peak working set.
[Benchmark method](benchmark-method.md)
