"""Optional adapter for explicitly supplied, compatible ONNX files."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np

from ..audio import AudioBuffer
from ..capabilities import ModelCapability
from ..frontends.log_mel import (
    FRAME_RATE_HZ,
    MODEL_CHANNELS,
    OVERLAP,
    SAMPLE_RATE,
    WINDOW,
    Aggregation,
    HintChannels,
    encode_hints,
    extract_features,
    feature_windows,
    window_weights,
)
from ..hints import RhythmHint
from ..observations import RhythmObservations
from ..profiling import TimingSink, timed

_WIDTHS = dict(beat=1, downbeat=1, non_downbeat=1, tempo=251, meter=13)


@dataclass(frozen=True)
class ModelLayout:
    input: str = "features"
    beat: str = "beat"
    downbeat: str = "downbeat"
    non_downbeat: str = "non_downbeat"
    tempo: str = "tempo"
    meter: str = "meter"

    def __post_init__(self) -> None:
        values = list(asdict(self).values())
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("ONNX tensor names must be nonempty strings")
        if len(set(values)) != len(values):
            raise ValueError("ONNX input and output names must be distinct")


def _match_tensor(tensors, name: str, expected: tuple[int, ...]) -> None:
    for found in tensors:
        if found.name == name and tuple(found.shape) == expected and found.type == "tensor(float)":
            return
    available = ", ".join(f"{item.name} {item.shape} {item.type}" for item in tensors)
    raise ValueError(
        f"Expected ONNX tensor {name!r} {expected} float32. Found {available or 'none'}"
    )


def validate_session(session, layout: ModelLayout) -> None:
    inputs = session.get_inputs()
    _match_tensor(inputs, layout.input, (1, WINDOW, MODEL_CHANNELS))
    if len(inputs) != 1:
        raise ValueError("ONNX model must expose a single feature input")
    for head, width in _WIDTHS.items():
        _match_tensor(session.get_outputs(), getattr(layout, head), (1, WINDOW, width))


def _predict_window(session, layout: ModelLayout, window: np.ndarray) -> dict[str, np.ndarray]:
    names = [getattr(layout, head) for head in _WIDTHS]
    try:
        values = session.run(names, {layout.input: window[None]})
    except Exception as exc:
        raise ValueError(f"Could not run compatible ONNX model: {exc}") from exc

    outputs = {}
    for (head, width), value in zip(_WIDTHS.items(), values, strict=True):
        if value.shape != (1, WINDOW, width) or not np.isfinite(value).all():
            raise ValueError(f"Invalid ONNX output shape or nonfinite values for {head}")
        if value.min() < 0 or value.max() > 1:
            raise ValueError(f"ONNX output {head} must contain probabilities in [0, 1]")
        if width > 1 and not np.allclose(value.sum(axis=-1), 1, atol=1e-4, rtol=0):
            raise ValueError(f"ONNX output {head} rows must sum to one")
        outputs[head] = value[0]
    return outputs


class OnnxLocalModel:
    name = "onnx-local"

    def __init__(
        self,
        model: str | Path,
        *,
        layout: ModelLayout | None = None,
        hint_channels: HintChannels | None = None,
        aggregation: Aggregation = "crossfade",
        timing: TimingSink | None = None,
    ) -> None:
        self.path = Path(model).expanduser().resolve()
        if not self.path.is_file():
            raise ValueError(f"ONNX model not found: {self.path}. Supply --model FILE.onnx.")
        if aggregation not in ("crossfade", "keep-first", "keep-center"):
            raise ValueError(f"Unknown aggregation {aggregation!r}")
        self.identifier = self.path.name
        self.layout = layout if layout is not None else ModelLayout()
        self.hint_channels = hint_channels
        self.aggregation = aggregation
        self._timing = timing
        self._stack = None
        self._load_lock = Lock()

    @property
    def capabilities(self) -> ModelCapability:
        streams = (
            ModelCapability.BEAT_DENSE
            | ModelCapability.DOWNBEAT_DENSE
            | ModelCapability.NON_DOWNBEAT_DENSE
            | ModelCapability.TEMPO_DENSE
            | ModelCapability.METER_DENSE
        )
        if self.hint_channels is not None:
            streams |= ModelCapability.BEAT_HINTS | ModelCapability.DOWNBEAT_HINTS
        return streams

    def _load(self):
        with self._load_lock:
            if self._stack is not None:
                return self._stack
            with timed("model_load", self._timing):
                try:
                    import onnxruntime as ort
                except (ImportError, OSError) as exc:
                    raise RuntimeError("Local ONNX inference requires tempo-map[onnx]") from exc
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                checkpoint = self.path.read_bytes()
                try:
                    session = ort.InferenceSession(
                        checkpoint, sess_options=options, providers=["CPUExecutionProvider"]
                    )
                except Exception as exc:
                    raise ValueError(
                        f"Could not load compatible ONNX model {self.path}: {exc}"
                    ) from exc
                validate_session(session, self.layout)
                probe = np.zeros((WINDOW, MODEL_CHANNELS), dtype=np.float32)
                _predict_window(session, self.layout, probe)
                self._stack = session, sha256(checkpoint).hexdigest(), ort.__version__
            return self._stack

    def inspect(self) -> dict:
        session, digest, runtime = self._load()
        return {
            "backend": self.name,
            "model": self.identifier,
            "sha256": digest,
            "onnxruntime_version": runtime,
            "provider": session.get_providers()[0],
            "tensor_names": asdict(self.layout),
            "inputs": {item.name: item.shape for item in session.get_inputs()},
            "outputs": {item.name: item.shape for item in session.get_outputs()},
            "hint_channels": None if self.hint_channels is None else asdict(self.hint_channels),
        }

    def analyze(
        self, audio: AudioBuffer, *, hints: Sequence[RhythmHint] = ()
    ) -> RhythmObservations:
        if hints and self.hint_channels is None:
            raise ValueError("Model conditioning requires an explicit hint-channel mapping")
        if any(hint.time_seconds > audio.duration_seconds for hint in hints):
            raise ValueError("Hint exceeds the source audio duration")

        session, digest, runtime = self._load()
        with timed("frontend", self._timing):
            mel = extract_features(audio)
            features = np.concatenate(
                (mel, encode_hints(len(mel), hints, self.hint_channels)), axis=1
            )
        count = len(features)
        outputs = {
            head: np.zeros((count, width), dtype=np.float32) for head, width in _WIDTHS.items()
        }
        with timed("inference", self._timing):
            for start, valid, window in feature_windows(features):
                values = _predict_window(session, self.layout, window)
                weights = window_weights(start, valid, count, self.aggregation)[:, None]
                for head, value in values.items():
                    outputs[head][start : start + valid] += weights * value[:valid]

        return RhythmObservations(
            FRAME_RATE_HZ,
            count,
            audio.duration_seconds,
            self.name,
            self.identifier,
            beat_probability=outputs["beat"][:, 0],
            downbeat_probability=outputs["downbeat"][:, 0],
            non_downbeat_probability=outputs["non_downbeat"][:, 0],
            tempo_probability=outputs["tempo"],
            tempo_values_bpm=np.arange(_WIDTHS["tempo"], dtype=np.float32),
            meter_probability=outputs["meter"],
            meter_values=np.arange(_WIDTHS["meter"], dtype=np.int32),
            metadata={
                "checkpoint_sha256": digest,
                "onnxruntime_version": runtime,
                "device": "cpu",
                "model_sample_rate": SAMPLE_RATE,
                "channel_handling": "mean",
                "window_frames": WINDOW,
                "overlap_frames": OVERLAP,
                "aggregation": self.aggregation,
                "tensor_names": asdict(self.layout),
                "hint_channels": None if self.hint_channels is None else asdict(self.hint_channels),
            },
        )
