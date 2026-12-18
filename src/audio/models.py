"""Data models, configuration and exceptions for PipeWire audio capture."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from audio.processing import PCM_S16_SAMPLE_WIDTH, pcm_s16le_to_mono_16k

if TYPE_CHECKING:
    from config import Settings


class PipeWireError(RuntimeError):
    """Base error for PipeWire audio capture failures."""


class PipeWireUnavailableError(PipeWireError):
    """Raised when PipeWire binaries are missing or the daemon is unreachable."""


class DefaultSinkNotFoundError(PipeWireError):
    """Raised when no valid default PipeWire Audio/Sink can be resolved."""


class DefaultSourceNotFoundError(PipeWireError):
    """Raised when no valid default PipeWire Audio/Source can be resolved."""


@dataclass(frozen=True)
class AudioNodeInfo:
    """Base metadata describing a resolved PipeWire audio node."""

    node_id: int | None
    serial: str | None
    node_name: str
    description: str
    media_class: str = "Audio/Sink"

    @property
    def target_spec(self) -> str:
        """Return the safest target identifier for pw-record --target."""
        if self.serial and self.serial.strip():
            return self.serial.strip()
        return self.node_name


@dataclass(frozen=True)
class AudioSinkInfo(AudioNodeInfo):
    """Metadata describing a resolved PipeWire Audio/Sink."""

    media_class: str = "Audio/Sink"


@dataclass(frozen=True)
class AudioSourceInfo(AudioNodeInfo):
    """Metadata describing a resolved PipeWire Audio/Source."""

    media_class: str = "Audio/Source"


@dataclass(frozen=True)
class AudioCaptureConfig:
    """Configuration for continuous PipeWire system-output capture."""

    sample_rate: int = 48000
    channels: int = 2
    sample_width: int = PCM_S16_SAMPLE_WIDTH
    chunk_duration_ms: int = 200
    latency_ms: int = 100
    wav_path: Path | None = None
    sink_poll_interval_s: float = 1.0
    startup_timeout_s: float = 3.0
    stop_timeout_s: float = 2.0
    pw_record_bin: str = "pw-record"
    wpctl_bin: str = "wpctl"
    pw_dump_bin: str = "pw-dump"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.channels <= 0:
            raise ValueError(f"channels must be positive, got {self.channels}")
        if self.sample_width != PCM_S16_SAMPLE_WIDTH:
            raise ValueError(
                f"sample_width must be {PCM_S16_SAMPLE_WIDTH} (s16le), got {self.sample_width}"
            )
        if not (100 <= self.chunk_duration_ms <= 500):
            raise ValueError(
                f"chunk_duration_ms must be between 100 and 500 ms, got {self.chunk_duration_ms}"
            )
        if not (10 <= self.latency_ms <= 500):
            raise ValueError(
                f"latency_ms must be between 10 and 500 ms, got {self.latency_ms}"
            )
        if self.frames_per_chunk <= 0:
            raise ValueError("sample_rate and chunk_duration_ms must yield at least 1 frame")
        if self.sink_poll_interval_s <= 0:
            raise ValueError(
                f"sink_poll_interval_s must be positive, got {self.sink_poll_interval_s}"
            )
        if self.startup_timeout_s <= 0:
            raise ValueError(f"startup_timeout_s must be positive, got {self.startup_timeout_s}")
        if self.stop_timeout_s <= 0:
            raise ValueError(f"stop_timeout_s must be positive, got {self.stop_timeout_s}")
        for attr in ("pw_record_bin", "wpctl_bin", "pw_dump_bin"):
            value = getattr(self, attr)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{attr} must be a non-empty string")
        if self.wav_path is not None and not isinstance(self.wav_path, Path):
            object.__setattr__(self, "wav_path", Path(self.wav_path))

    @property
    def frame_size(self) -> int:
        """Bytes per interleaved PCM audio frame."""
        return self.channels * self.sample_width

    @property
    def frames_per_chunk(self) -> int:
        """Number of audio frames contained in each emitted chunk."""
        return (self.sample_rate * self.chunk_duration_ms) // 1000

    @property
    def bytes_per_chunk(self) -> int:
        """Exact byte size of each emitted chunk."""
        return self.frames_per_chunk * self.frame_size

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        wav_path: Path | str | None = None,
        session_name: str | None = None,
        **overrides: Any,
    ) -> AudioCaptureConfig:
        """Build an AudioCaptureConfig integrated with application Settings."""
        resolved_wav_path: Path | None
        if wav_path is not None:
            resolved_wav_path = Path(wav_path)
        elif settings.save_wav:
            raw_name = (session_name or "").strip()
            if raw_name:
                if (
                    "/" in raw_name
                    or "\\" in raw_name
                    or "\x00" in raw_name
                    or ".." in raw_name
                    or raw_name in {".", ".."}
                ):
                    raise ValueError(
                        "session_name must not contain path separators or traversal segments."
                    )
            else:
                raw_name = f"recording-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
            filename = raw_name if raw_name.endswith(".wav") else f"{raw_name}.wav"
            resolved_wav_path = Path(settings.data_dir) / "recordings" / filename
        else:
            resolved_wav_path = None

        return cls(wav_path=resolved_wav_path, **overrides)


@dataclass(frozen=True)
class AudioChunk:
    """Single chunk of captured raw s16le PCM audio."""

    pcm_s16le: bytes
    sample_rate: int
    channels: int
    sample_width: int
    sequence: int
    timestamp_s: float
    duration_s: float
    sink_name: str
    source_kind: Literal["sink", "source"] = "sink"

    def to_mono_16k(self) -> np.ndarray:
        """Convert this chunk to a 1D float32 mono 16 kHz array in [-1.0, 1.0]."""
        return pcm_s16le_to_mono_16k(
            self.pcm_s16le,
            sample_rate=self.sample_rate,
            channels=self.channels,
        )
