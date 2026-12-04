"""Command-line entry point for offline tempo-map analysis."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

from . import __version__
from .analysis import analyze
from .audio import load_audio
from .decoders.adaptive import AdaptiveConfig, AdaptiveDecoder
from .decoders.direct import DirectDecoder
from .decoders.structured import StructuredConfig, StructuredDecoder
from .exporters.click_export import render_click
from .exporters.json_export import read_json, write_json
from .exporters.midi_export import export_midi
from .exporters.observations_export import write_observations, write_skipped_observations
from .frontends.log_mel import HintChannels
from .hints import RhythmHint
from .metrics import compare_maps
from .models.beat_this import BeatThisModel
from .models.onnx_local import ModelLayout, OnnxLocalModel
from .profiling import timed


def _hints(path: Path | None) -> tuple[RhythmHint, ...]:
    if path is None:
        return ()
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list):
        raise ValueError("Hints JSON must contain an array of beat and downbeat hints")
    try:
        return tuple(RhythmHint(**item) for item in values)
    except TypeError as exc:
        raise ValueError(f"Invalid hints file {path}: {exc}") from exc


def _make_backend(args, timing):
    if args.backend == "onnx-local":
        if args.model is None:
            raise ValueError("Local ONNX inference requires --model FILE.onnx")
        if getattr(args, "mode", None) is not None:
            raise ValueError("--mode applies only to Beat This")
        layout = {}
        if args.model_layout is not None:
            layout = json.loads(args.model_layout.read_text(encoding="utf-8"))
            if not isinstance(layout, dict) or set(layout) - {
                "tensor_names",
                "hint_channels",
                "aggregation",
            }:
                raise ValueError(
                    "Model layout JSON supports tensor_names, hint_channels, and aggregation"
                )
        try:
            tensor_names = ModelLayout(**layout.get("tensor_names", {}))
            channel_values = layout.get("hint_channels")
            channels = None if channel_values is None else HintChannels(**channel_values)
        except TypeError as exc:
            raise ValueError(f"Invalid model layout: {exc}") from exc
        return OnnxLocalModel(
            args.model,
            layout=tensor_names,
            hint_channels=channels,
            aggregation=layout.get("aggregation", "crossfade"),
            timing=timing,
        )
    if args.model_layout is not None:
        raise ValueError("--model-layout applies only to local ONNX")
    return BeatThisModel(
        args.model or "small0", mode=args.mode or "events", offline=args.offline, timing=timing
    )


def _add_analyze(parser):
    parser.add_argument("audio", type=Path)
    parser.add_argument("--backend", choices=["beat-this", "onnx-local"], default="beat-this")
    parser.add_argument("--model", help="small0, final0, or a local model path")
    parser.add_argument(
        "--model-layout",
        type=Path,
        help="ONNX tensor names and conditioning configuration",
    )
    parser.add_argument("--mode", choices=["events", "dense"])
    parser.add_argument(
        "--offline", action="store_true", help="Only load cached or local model files"
    )
    parser.add_argument("--decoder", choices=["direct", "structured", "adaptive"], default="direct")
    parser.add_argument("--fade-policy", choices=["performance", "bounded-grid", "grid"])
    parser.add_argument("--hints", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to AUDIO.tempo-map.json")
    parser.add_argument("--save-observations", type=Path, metavar="FILE.npz")
    parser.add_argument("--relevant-start", type=float)
    parser.add_argument("--relevant-end", type=float)
    parser.add_argument("--tempo-min", type=float, help="Minimum tempo for a structured decoder")
    parser.add_argument("--tempo-max", type=float, help="Maximum tempo for a structured decoder")
    parser.add_argument(
        "--meter", type=int, help="Optional beats-per-bar prior for a structured decoder"
    )


def _make_decoder(args):
    settings = {
        key: value
        for key, value in {
            "tempo_min_bpm": args.tempo_min,
            "tempo_max_bpm": args.tempo_max,
            "meter_prior": args.meter,
        }.items()
        if value is not None
    }
    if args.decoder == "direct":
        if settings:
            raise ValueError("--tempo-min, --tempo-max, and --meter require a structured decoder")
        return DirectDecoder()
    if args.decoder == "adaptive":
        return AdaptiveDecoder(AdaptiveConfig(**settings))
    return StructuredDecoder(StructuredConfig(**settings))


def _analyze(args) -> None:
    started = perf_counter()
    timings = {}

    def record(stage, seconds):
        timings[stage] = timings.get(stage, 0.0) + seconds

    model = _make_backend(args, record)
    output = args.output or args.audio.with_suffix(".tempo-map.json")
    inputs = [args.audio, args.hints, args.model_layout]
    if isinstance(model, BeatThisModel):
        inputs.append(model.checkpoint_path)
    elif isinstance(model, OnnxLocalModel):
        inputs.append(model.path)
    sources = {path.resolve() for path in inputs if path is not None}
    destinations = [path.resolve() for path in (output, args.save_observations) if path is not None]
    if len(set(destinations)) != len(destinations) or sources.intersection(destinations):
        raise ValueError("Input and output files must use distinct paths")

    hints = _hints(args.hints)
    decoder = _make_decoder(args)
    fade_policy = args.fade_policy or (
        "performance" if decoder.name == "direct" else "bounded-grid"
    )
    with timed("audio_read", record):
        audio = load_audio(args.audio)
    sink = (
        None
        if args.save_observations is None
        else partial(write_observations, path=args.save_observations)
    )
    result = analyze(
        audio,
        model=model,
        decoder=decoder,
        hints=hints,
        relevant_start_seconds=args.relevant_start,
        relevant_end_seconds=args.relevant_end,
        fade_policy=fade_policy,
        observation_sink=sink,
        timing=record,
    )
    if args.save_observations is not None and "inference_skipped" in result.metadata:
        write_skipped_observations(result, args.save_observations)
    with timed("json_export", record):
        write_json(result, output)

    downbeats = sum(beat.is_downbeat for beat in result.beats)
    tempo = (
        "unknown"
        if not result.tempo_nodes
        else f"{median(n.bpm for n in result.tempo_nodes):.2f} BPM"
    )
    meters = sorted({m.beats_per_bar for m in result.meter_changes})
    meter = "unknown" if not meters else ", ".join(map(str, meters)) + " beats/bar"
    configured_model = result.analysis["model"] or getattr(model, "identifier", "unknown")
    print(f"{model.name}/{configured_model} via {result.analysis['decoder']} [{fade_policy}]")
    print(
        f"{result.duration_seconds:.3f} s, {len(result.beats)} beats, {downbeats} downbeats, {tempo}, meter {meter}"
    )
    for warning in result.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    print("Stages: " + ", ".join(f"{key} {seconds:.3f} s" for key, seconds in timings.items()))
    print(f"Total {perf_counter() - started:.3f} s. Wrote {output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tempo-map", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    _add_analyze(commands.add_parser("analyze", help="Analyze audio and export a tempo map"))
    inspect = commands.add_parser(
        "inspect-model", help="Validate a local ONNX model and show its tensors"
    )
    inspect.add_argument("--backend", choices=["onnx-local"], default="onnx-local")
    inspect.add_argument("--model", required=True)
    inspect.add_argument("--model-layout", type=Path)
    compare = commands.add_parser("compare", help="Compare predicted and annotated tempo-map JSON")
    compare.add_argument("reference", type=Path)
    compare.add_argument("estimate", type=Path)
    compare.add_argument("--tolerance-ms", type=float, default=70.0)
    compare.add_argument("--coverage-start", type=float)
    compare.add_argument("--coverage-end", type=float)
    click = commands.add_parser("render-click", help="Render a PCM WAV click track from a map")
    click.add_argument("result", type=Path)
    click.add_argument("output", type=Path)
    click.add_argument("--sample-rate", type=int, default=44100)
    click.add_argument("--gain", type=float, default=0.75)
    midi = commands.add_parser("export-midi", help="Export MIDI tempo and meter tracks")
    midi.add_argument("result", type=Path)
    midi.add_argument("output", type=Path)
    midi.add_argument("--clicks", action="store_true")
    midi.add_argument("--ppq", type=int, default=960)
    midi.add_argument(
        "--meter-denominator",
        type=int,
        default=4,
        help="Fallback denominator when meter has only a beat count",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect-model":
            print(json.dumps(_make_backend(args, None).inspect(), indent=2))
        elif args.command == "analyze":
            _analyze(args)
        elif args.command == "compare":
            report = compare_maps(
                read_json(args.reference),
                read_json(args.estimate),
                start=args.coverage_start,
                end=args.coverage_end,
                tolerance_ms=args.tolerance_ms,
            )
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            if args.result.resolve() == args.output.resolve():
                raise ValueError("Input and output files must use distinct paths")
            result = read_json(args.result)
            if args.command == "render-click":
                render_click(result, args.output, sample_rate=args.sample_rate, gain=args.gain)
            else:
                export_midi(
                    result,
                    args.output,
                    ppq=args.ppq,
                    include_clicks=args.clicks,
                    default_denominator=args.meter_denominator,
                )
            print(f"Wrote {args.output}")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"tempo-map: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
