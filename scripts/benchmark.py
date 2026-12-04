"""Evaluate cached local models and decoders on annotated audio."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from tempo_map.audio import load_audio
from tempo_map.decoders.adaptive import AdaptiveDecoder
from tempo_map.decoders.direct import DirectDecoder
from tempo_map.decoders.structured import StructuredDecoder
from tempo_map.exporters._files import atomic_file
from tempo_map.exporters.json_export import read_json
from tempo_map.metrics import compare_maps
from tempo_map.models.base import validate_model_output
from tempo_map.models.beat_this import BeatThisModel
from tempo_map.models.onnx_local import OnnxLocalModel
from tempo_map.profiling import peak_resident_bytes, timed

DECODERS = {
    "direct": DirectDecoder,
    "structured": StructuredDecoder,
    "adaptive": AdaptiveDecoder,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "reference", type=Path, help="Canonical tempo-map/v1 JSON with annotated range"
    )
    parser.add_argument("--backend", choices=["beat-this", "onnx-local"], default="beat-this")
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=["events", "dense"], default="dense")
    parser.add_argument("--decoders", nargs="+", choices=list(DECODERS), default=list(DECODERS))
    parser.add_argument(
        "--fade-policy",
        choices=["performance", "bounded-grid", "grid"],
        help="Apply one policy to all selected decoders. Defaults to performance for direct "
        "and bounded-grid for structured decoders.",
    )
    parser.add_argument("--coverage-start", type=float)
    parser.add_argument("--coverage-end", type=float)
    parser.add_argument("--tolerance-ms", type=float, default=70)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.decoders = list(dict.fromkeys(args.decoders))
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.backend == "onnx-local" and not args.model:
        parser.error("onnx-local requires --model FILE.onnx")
    fade_policies = {
        name: args.fade_policy or ("performance" if name == "direct" else "bounded-grid")
        for name in args.decoders
    }
    for name, policy in fade_policies.items():
        if policy not in DECODERS[name].fade_policies:
            supported = ", ".join(sorted(DECODERS[name].fade_policies))
            parser.error(
                f"{name} does not support --fade-policy {policy}. "
                f"Use --fade-policy {supported} or exclude {name} with --decoders."
            )
    timings = {}

    def record(stage, seconds):
        timings[stage] = timings.get(stage, 0.0) + seconds

    if args.backend == "beat-this":
        model = BeatThisModel(args.model or "small0", mode=args.mode, offline=True, timing=record)
        model_path = model.checkpoint_path
    else:
        model = OnnxLocalModel(args.model, timing=record)
        model_path = model.path
    inputs = {args.audio.resolve(), args.reference.resolve(), model_path.resolve()}
    if args.output is not None and args.output.resolve() in inputs:
        parser.error("Inputs and output must use distinct paths")
    reference = read_json(args.reference)
    with timed("audio_read", record):
        audio = load_audio(args.audio)
    audio_read_seconds = timings["audio_read"]

    runs = []
    for _ in range(args.repeat):
        timings.clear()
        started, cpu_started = perf_counter(), process_time()
        observations = validate_model_output(model, audio, model.analyze(audio))
        decoded = {}
        for name in args.decoders:
            fade_policy = fade_policies[name]
            with timed(f"decode_{name}", record):
                tempo_map = DECODERS[name]().decode(observations, fade_policy=fade_policy)
            decoded[name] = compare_maps(
                reference,
                tempo_map,
                start=args.coverage_start,
                end=args.coverage_end,
                tolerance_ms=args.tolerance_ms,
            )
            decoded[name]["fade_policy"] = fade_policy
        runs.append(
            {
                "stages_seconds": dict(timings),
                "wall_seconds": perf_counter() - started,
                "cpu_seconds": process_time() - cpu_started,
                "peak_process_memory_mib": peak_resident_bytes() / (1024 * 1024),
                "decoders": decoded,
            }
        )
    payload = {
        "platform": platform.platform(),
        "audio": str(args.audio),
        "audio_duration_seconds": audio.duration_seconds,
        "audio_read_seconds": audio_read_seconds,
        "backend": model.name,
        "checkpoint": model.identifier,
        "mode": args.mode if model.name == "beat-this" else "dense",
        "model_metadata": dict(observations.metadata),
        "median_wall_seconds": float(np.median([run["wall_seconds"] for run in runs])),
        "runs": runs,
    }
    text = json.dumps(payload, indent=2, allow_nan=False, default=dict) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        with atomic_file(args.output) as output:
            output.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
