"""Data models, configuration, timestamp formatting and exceptions for transcription."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from audio.processing import TARGET_SAMPLE_RATE
from config import DEVICE_DEFAULTS, DeviceType

if TYPE_CHECKING:
    from faster_whisper.vad import VadOptions

    from config import Settings


class TranscriptionError(RuntimeError):
    """Base error for speech transcription failures."""


class ModelLoadError(TranscriptionError):
    """Raised when loading the local Whisper model fails."""


def format_timestamp_mmss(seconds: float) -> str:
    """Format a non-negative timestamp in seconds as ``MM:SS`` (minutes may exceed 59)."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError(f"seconds must be a real number, got {type(seconds).__name__}")
    if math.isnan(seconds) or math.isinf(seconds):
        raise ValueError(f"seconds must be finite, got {seconds!r}")
    if seconds < 0:
        raise ValueError(f"seconds must be non-negative, got {seconds}")

    total_seconds = int(seconds)
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def _require_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class DeviceResolution:
    """Resolved execution device and model parameters after runtime initialization."""

    requested_device: DeviceType
    active_device: DeviceType
    model_name: str
    compute_type: str
    fell_back_to_cpu: bool = False
    fallback_reason: str | None = None


@dataclass(frozen=True)
class VadConfig:
    """Silero VAD parameters mirroring ``faster_whisper.vad.VadOptions``."""

    threshold: float = 0.5
    neg_threshold: float | None = None
    min_speech_duration_ms: int = 250
    max_speech_duration_s: float = float("inf")
    min_silence_duration_ms: int = 500
    speech_pad_ms: int = 250

    def __post_init__(self) -> None:
        _require_finite(self.threshold, "threshold")
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {self.threshold}")
        if self.neg_threshold is not None:
            _require_finite(self.neg_threshold, "neg_threshold")
            if not (0.0 <= self.neg_threshold <= 1.0):
                raise ValueError(
                    f"neg_threshold must be between 0.0 and 1.0, got {self.neg_threshold}"
                )
            if self.neg_threshold > self.threshold:
                raise ValueError(
                    f"neg_threshold ({self.neg_threshold}) cannot exceed threshold "
                    f"({self.threshold})"
                )
        if isinstance(self.min_speech_duration_ms, bool) or self.min_speech_duration_ms < 0:
            raise ValueError(
                f"min_speech_duration_ms must be >= 0, got {self.min_speech_duration_ms}"
            )
        if (
            isinstance(self.max_speech_duration_s, bool)
            or math.isnan(self.max_speech_duration_s)
            or self.max_speech_duration_s <= 0
        ):
            raise ValueError(
                f"max_speech_duration_s must be > 0, got {self.max_speech_duration_s}"
            )
        if isinstance(self.min_silence_duration_ms, bool) or self.min_silence_duration_ms < 0:
            raise ValueError(
                f"min_silence_duration_ms must be >= 0, got {self.min_silence_duration_ms}"
            )
        if isinstance(self.speech_pad_ms, bool) or self.speech_pad_ms < 0:
            raise ValueError(f"speech_pad_ms must be >= 0, got {self.speech_pad_ms}")

    def to_vad_options(self) -> VadOptions:
        """Convert this configuration into a ``faster_whisper.vad.VadOptions`` instance."""
        from faster_whisper.vad import VadOptions

        return VadOptions(
            threshold=self.threshold,
            neg_threshold=self.neg_threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            max_speech_duration_s=self.max_speech_duration_s,
            min_silence_duration_ms=self.min_silence_duration_ms,
            speech_pad_ms=self.speech_pad_ms,
        )


@dataclass(frozen=True)
class TranscriptionConfig:
    """Configuration for VAD windowing and local faster-whisper transcription."""

    device: DeviceType = "cuda"
    model_name: str = DEVICE_DEFAULTS["cuda"][0]
    compute_type: str = DEVICE_DEFAULTS["cuda"][1]
    cpu_fallback_model: str = DEVICE_DEFAULTS["cpu"][0]
    cpu_fallback_compute_type: str = DEVICE_DEFAULTS["cpu"][1]
    auto_fallback_to_cpu: bool = True
    language: str | None = "pt"
    sample_rate: int = TARGET_SAMPLE_RATE
    min_window_s: float = 2.0
    max_window_s: float = 5.0
    overlap_s: float = 0.5
    vad_filter: bool = True
    vad: VadConfig = field(default_factory=VadConfig)
    beam_size: int = 5
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    cpu_threads: int = 0
    download_root: Path | None = None
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if self.device not in ("cuda", "cpu"):
            raise ValueError(f"device must be 'cuda' or 'cpu', got {self.device!r}")

        for attr in (
            "model_name",
            "compute_type",
            "cpu_fallback_model",
            "cpu_fallback_compute_type",
        ):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{attr} must be a non-empty string")
            if val != val.strip():
                object.__setattr__(self, attr, val.strip())

        if self.language is not None:
            if not isinstance(self.language, str) or not self.language.strip():
                raise ValueError("language must be a non-empty string or None")
            if self.language != self.language.strip():
                object.__setattr__(self, "language", self.language.strip())

        if isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")

        _require_finite(self.min_window_s, "min_window_s")
        _require_finite(self.max_window_s, "max_window_s")
        _require_finite(self.overlap_s, "overlap_s")
        if self.min_window_s <= 0:
            raise ValueError(f"min_window_s must be positive, got {self.min_window_s}")
        if self.max_window_s < self.min_window_s:
            raise ValueError(
                f"max_window_s ({self.max_window_s}) must be >= min_window_s ({self.min_window_s})"
            )
        if not (0.0 <= self.overlap_s < self.min_window_s):
            raise ValueError(
                f"overlap_s ({self.overlap_s}) must satisfy 0.0 <= overlap_s < min_window_s "
                f"({self.min_window_s})"
            )

        if not isinstance(self.vad, VadConfig):
            raise ValueError(f"vad must be a VadConfig instance, got {type(self.vad).__name__}")
        if self.vad.speech_pad_ms / 1000.0 >= self.min_window_s:
            raise ValueError(
                f"vad.speech_pad_ms ({self.vad.speech_pad_ms} ms) must be less than "
                f"min_window_s ({self.min_window_s} s)"
            )

        if isinstance(self.beam_size, bool) or self.beam_size < 1:
            raise ValueError(f"beam_size must be >= 1, got {self.beam_size}")

        _require_finite(self.no_speech_threshold, "no_speech_threshold")
        if not (0.0 <= self.no_speech_threshold <= 1.0):
            raise ValueError(
                f"no_speech_threshold must be between 0.0 and 1.0, got {self.no_speech_threshold}"
            )

        if isinstance(self.cpu_threads, bool) or self.cpu_threads < 0:
            raise ValueError(f"cpu_threads must be >= 0, got {self.cpu_threads}")

        if self.download_root is not None and not isinstance(self.download_root, Path):
            object.__setattr__(self, "download_root", Path(self.download_root))

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> TranscriptionConfig:
        """Build a TranscriptionConfig from application ``Settings`` with optional overrides."""
        params: dict[str, Any] = {
            "device": settings.device,
            "model_name": settings.effective_whisper_model,
            "compute_type": settings.effective_whisper_compute_type,
            "language": settings.whisper_language,
        }
        params.update(overrides)
        return cls(**params)


@dataclass(frozen=True)
class AudioWindow:
    """Buffered mono 16 kHz float32 audio window ready for transcription."""

    audio: np.ndarray
    sample_rate: int
    start_s: float
    end_s: float
    overlap_prefix_s: float = 0.0
    is_forced_cut: bool = False
    is_final: bool = False

    def __post_init__(self) -> None:
        arr = np.asarray(self.audio, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"AudioWindow audio must be a 1D array, got {arr.ndim}D")
        if not np.isfinite(arr).all():
            raise ValueError("AudioWindow audio must contain only finite values (no NaN or Inf)")
        if arr is not self.audio:
            object.__setattr__(self, "audio", arr)

        if isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        _require_finite(self.start_s, "start_s")
        _require_finite(self.end_s, "end_s")
        _require_finite(self.overlap_prefix_s, "overlap_prefix_s")
        if self.start_s < 0:
            raise ValueError(f"start_s must be non-negative, got {self.start_s}")
        if self.end_s < self.start_s:
            raise ValueError(f"end_s ({self.end_s}) must be >= start_s ({self.start_s})")
        if self.overlap_prefix_s < 0:
            raise ValueError(
                f"overlap_prefix_s must be non-negative, got {self.overlap_prefix_s}"
            )

    @property
    def duration_s(self) -> float:
        """Duration of this audio window in seconds."""
        return self.end_s - self.start_s


@dataclass(frozen=True)
class TranscribedSegment:
    """Single transcribed speech segment with timestamps and sliced 16 kHz audio."""

    sequence: int
    t_ini: float
    t_fim: float
    text: str
    audio: np.ndarray
    sample_rate: int = TARGET_SAMPLE_RATE
    language: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    inference_time_s: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or self.sequence < 0:
            raise ValueError(f"sequence must be >= 0, got {self.sequence}")
        _require_finite(self.t_ini, "t_ini")
        _require_finite(self.t_fim, "t_fim")
        _require_finite(self.inference_time_s, "inference_time_s")
        if self.t_ini < 0:
            raise ValueError(f"t_ini must be non-negative, got {self.t_ini}")
        if self.t_fim < self.t_ini:
            raise ValueError(f"t_fim ({self.t_fim}) must be >= t_ini ({self.t_ini})")
        if self.inference_time_s < 0:
            raise ValueError(
                f"inference_time_s must be non-negative, got {self.inference_time_s}"
            )
        if isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        arr = np.asarray(self.audio, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"TranscribedSegment audio must be 1D, got {arr.ndim}D")
        if arr is not self.audio:
            object.__setattr__(self, "audio", arr)

    @property
    def texto(self) -> str:
        """Portuguese alias for ``text``."""
        return self.text

    @property
    def duration_s(self) -> float:
        """Segment duration in seconds."""
        return self.t_fim - self.t_ini

    @property
    def mm_ss(self) -> str:
        """Start timestamp formatted as ``MM:SS``."""
        return format_timestamp_mmss(self.t_ini)

    @property
    def formatted_timestamp(self) -> str:
        """Start timestamp formatted as ``[MM:SS]``."""
        return f"[{self.mm_ss}]"

    @property
    def rtf(self) -> float | None:
        """Real-Time Factor (inference_time_s / duration_s), or None when duration is 0."""
        if self.duration_s <= 0:
            return None
        return self.inference_time_s / self.duration_s

    def to_event_dict(self, *, include_audio: bool = False) -> dict[str, Any]:
        """Serialize this segment to an event dictionary suitable for streaming/WebSocket."""
        payload: dict[str, Any] = {
            "sequence": self.sequence,
            "t_ini": self.t_ini,
            "t_fim": self.t_fim,
            "duration_s": self.duration_s,
            "mm_ss": self.mm_ss,
            "formatted_timestamp": self.formatted_timestamp,
            "text": self.text,
            "texto": self.text,
            "sample_rate": self.sample_rate,
            "language": self.language,
            "avg_logprob": self.avg_logprob,
            "no_speech_prob": self.no_speech_prob,
            "inference_time_s": self.inference_time_s,
            "rtf": self.rtf,
        }
        if include_audio:
            payload["audio"] = self.audio
        return payload
