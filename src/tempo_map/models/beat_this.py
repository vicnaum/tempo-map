"""CPU adapter for the public Beat This checkpoints."""

import os
import sys
from collections.abc import Sequence
from functools import cached_property
from hashlib import file_digest
from importlib.metadata import version
from math import ceil
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
from scipy.special import expit

from ..audio import AudioBuffer
from ..capabilities import ModelCapability
from ..hints import RhythmHint
from ..observations import RhythmObservations
from ..profiling import TimingSink, timed

BeatThisMode = Literal["events", "dense"]
CHECKPOINTS = ("small0", "final0")
FRAME_RATE_HZ = 50.0


class BeatThisModel:
    name = "beat-this"

    def __init__(
        self,
        model: str | Path = "small0",
        *,
        mode: BeatThisMode = "events",
        offline: bool = False,
        timing: TimingSink | None = None,
    ) -> None:
        if mode not in ("events", "dense"):
            raise ValueError(f"Unknown Beat This mode {mode!r}")
        self._public_name = model if isinstance(model, str) and model in CHECKPOINTS else None
        self._local_path = None if self._public_name else Path(model).expanduser().resolve()
        if self._local_path is not None and not self._local_path.is_file():
            raise ValueError(f"Beat This checkpoint not found: {self._local_path}. Use --model.")
        self.identifier = self._public_name or self._local_path.name
        self.mode = mode
        self.offline = offline
        self._timing = timing
        self._stack = None
        self._load_lock = Lock()

    @property
    def capabilities(self) -> ModelCapability:
        if self.mode == "events":
            return ModelCapability.EVENT_BEATS | ModelCapability.EVENT_DOWNBEATS
        return ModelCapability.BEAT_DENSE | ModelCapability.DOWNBEAT_DENSE

    @cached_property
    def checkpoint_path(self) -> Path:
        """Resolve the checkpoint used by inference without importing Torch."""
        if self._local_path is not None:
            return self._local_path

        hub = sys.modules.get("torch.hub")
        if hub is not None:
            directory = Path(hub.get_dir())
        else:
            cache_home = os.environ.get("XDG_CACHE_HOME", "~/.cache")
            torch_home = os.environ.get("TORCH_HOME", os.path.join(cache_home, "torch"))
            directory = Path(os.path.expanduser(torch_home)) / "hub"
        return directory.absolute() / "checkpoints" / f"beat_this-{self._public_name}.ckpt"

    def _load(self):
        with self._load_lock:
            if self._stack is not None:
                return self._stack
            with timed("model_load", self._timing):
                try:
                    import torch
                    from beat_this.inference import CHECKPOINT_URL, Audio2Beats, Audio2Frames
                except (ImportError, OSError) as exc:
                    raise RuntimeError(
                        "Beat This requires a working tempo-map[beat-this] install"
                    ) from exc

                path = self.checkpoint_path
                if self._public_name is not None and not path.is_file():
                    if self.offline:
                        raise ValueError(
                            f"Checkpoint missing from offline cache: {path}. Supply --model."
                        )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        torch.hub.download_url_to_file(
                            f"{CHECKPOINT_URL}/{self._public_name}.ckpt", str(path)
                        )
                    except OSError as exc:
                        raise ValueError(
                            f"Could not download {self._public_name}. Supply --model FILE.ckpt: {exc}"
                        ) from exc

                signature = path.stat()
                with path.open("rb") as checkpoint:
                    sha256 = file_digest(checkpoint, "sha256").hexdigest()
                adapter = Audio2Beats if self.mode == "events" else Audio2Frames
                try:
                    engine = adapter(checkpoint_path=str(path), device="cpu", float16=False)
                except Exception as exc:
                    raise ValueError(f"Could not load Beat This checkpoint {path}: {exc}") from exc
                if path.stat() != signature:
                    after = path.stat()
                    if (after.st_ino, after.st_size, after.st_mtime_ns) != (
                        signature.st_ino,
                        signature.st_size,
                        signature.st_mtime_ns,
                    ):
                        raise ValueError(f"Beat This checkpoint changed while loading: {path}")
                self._stack = (engine, sha256, version("beat-this"), torch.__version__)
            return self._stack

    def analyze(
        self, audio: AudioBuffer, *, hints: Sequence[RhythmHint] = ()
    ) -> RhythmObservations:
        if hints:
            raise ValueError("Beat This does not support model conditioning. Use decoder hints.")
        if not len(audio.samples):
            empty = np.empty(0)
            fields = (
                {"event_beats_seconds": empty, "event_downbeats_seconds": empty}
                if self.mode == "events"
                else {"beat_probability": empty, "downbeat_probability": empty}
            )
            return RhythmObservations(
                FRAME_RATE_HZ, 0, audio.duration_seconds, self.name, self.identifier, **fields
            )

        engine, sha256, backend_version, torch_version = self._load()
        with timed("frontend", self._timing):
            # The centered frontend reflects 512 samples at 22,050 Hz.
            # Pad tiny inputs, then crop all outputs to the original timeline.
            minimum = ceil(1024 * audio.sample_rate / 22050)
            samples = audio.samples
            if len(samples) < minimum:
                samples = np.pad(samples, ((0, minimum - len(samples)), (0, 0)))
            spectrogram = engine.signal2spect(samples, audio.sample_rate)
        with timed("inference", self._timing):
            beat, downbeat = engine.spect2frames(spectrogram)

        duration = audio.duration_seconds
        end = len(audio.samples) * int(FRAME_RATE_HZ) // audio.sample_rate + 1
        beat, downbeat = beat[:end], downbeat[:end]
        if self.mode == "events":
            with timed("event_postprocessing", self._timing):
                beats, downbeats = engine.frames2beats(beat, downbeat)
            fields = {
                "event_beats_seconds": beats[beats <= duration],
                "event_downbeats_seconds": downbeats[downbeats <= duration],
            }
            count = 0
        else:
            fields = {
                "beat_probability": expit(beat.numpy()),
                "downbeat_probability": expit(downbeat.numpy()),
            }
            count = len(beat)

        return RhythmObservations(
            FRAME_RATE_HZ,
            count,
            duration,
            self.name,
            self.identifier,
            metadata={
                "package_version": backend_version,
                "torch_version": str(torch_version),
                "checkpoint_sha256": sha256,
                "device": "cpu",
                "mode": self.mode,
                "model_sample_rate": 22050,
                "channel_handling": "mean",
                "chunk_frames": 1500,
                "border_frames": 6,
                "aggregation": "keep_first",
                "postprocessing": "upstream-minimal" if self.mode == "events" else "sigmoid",
            },
            **fields,
        )
