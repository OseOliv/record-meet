"""Data models, configuration, events and exceptions for speaker diarization."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import SecretStr

from audio.processing import TARGET_SAMPLE_RATE
from config import (
    DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_DURATION_S,
    DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_SIMILARITY_THRESHOLD,
    DEFAULT_DIARIZATION_MIN_NEW_VOICE_DURATION_S,
    DEFAULT_DIARIZATION_NEW_VOICE_CONFIRMATION_COUNT,
    DEFAULT_DIARIZATION_SHORT_SEGMENT_SIMILARITY_THRESHOLD,
    DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD,
    DeviceType,
)
from transcription.models import TranscribedSegment, format_timestamp_mmss

if TYPE_CHECKING:
    from config import Settings

DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
DiarizationStatusType = Literal["ready", "degraded", "error"]


class DiarizationError(RuntimeError):
    """Base error for speaker diarization and voice identification failures."""


class MissingHFTokenError(DiarizationError):
    """Raised when HF_TOKEN is missing or empty while loading gated pyannote models."""


class GatedModelAccessError(DiarizationError):
    """Raised when Hugging Face denies access to gated pyannote models."""


class DiarizationLoadError(DiarizationError):
    """Raised when loading the pyannote pipeline or embedding extractor fails."""


class EmbeddingExtractionError(DiarizationError):
    """Raised when extracting a speaker embedding from an audio segment fails."""


class VoiceNotFoundError(DiarizationError):
    """Raised when attempting to access or rename a voice ID that does not exist."""


def _require_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_int(value: int, name: str, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _normalize_unit_vector(vector: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got {arr.ndim}D")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{name} must have a positive L2 norm")
    return (arr / np.float32(norm)).astype(np.float32, copy=False)


@dataclass(frozen=True)
class DiarizationDeviceResolution:
    """Resolved execution device and model identifiers after diarizer initialization."""

    requested_device: DeviceType
    active_device: DeviceType
    pipeline_model: str
    embedding_model: str | None = None
    fell_back_to_cpu: bool = False
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if self.requested_device not in ("cuda", "cpu"):
            raise ValueError(
                f"requested_device must be 'cuda' or 'cpu', got {self.requested_device!r}"
            )
        if self.active_device not in ("cuda", "cpu"):
            raise ValueError(f"active_device must be 'cuda' or 'cpu', got {self.active_device!r}")
        normalized_model = _require_non_empty_str(self.pipeline_model, "pipeline_model")
        if normalized_model != self.pipeline_model:
            object.__setattr__(self, "pipeline_model", normalized_model)
        if self.embedding_model is not None:
            stripped = self.embedding_model.strip() if isinstance(self.embedding_model, str) else ""
            if not isinstance(self.embedding_model, str):
                raise ValueError("embedding_model must be a string or None")
            object.__setattr__(self, "embedding_model", stripped or None)


@dataclass(frozen=True)
class DiarizationConfig:
    """Configuration for pyannote.audio diarization and online voice matching."""

    device: DeviceType = "cuda"
    auto_fallback_to_cpu: bool = True
    pipeline_model: str = DEFAULT_DIARIZATION_MODEL
    embedding_model: str | None = None
    hf_token: SecretStr | None = None
    similarity_threshold: float = DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD
    min_embedding_duration_s: float = 0.4
    min_new_voice_duration_s: float = DEFAULT_DIARIZATION_MIN_NEW_VOICE_DURATION_S
    short_segment_similarity_threshold: float = (
        DEFAULT_DIARIZATION_SHORT_SEGMENT_SIMILARITY_THRESHOLD
    )
    new_voice_confirmation_count: int = DEFAULT_DIARIZATION_NEW_VOICE_CONFIRMATION_COUNT
    instant_new_voice_similarity_threshold: float = (
        DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_SIMILARITY_THRESHOLD
    )
    instant_new_voice_duration_s: float = DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_DURATION_S
    use_vad_for_embeddings: bool = True
    sample_rate: int = TARGET_SAMPLE_RATE
    voice_label_prefix: str = "Voz"
    unknown_speaker_label: str = "Desconhecido"
    allow_degraded_mode: bool = True
    cache_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.device not in ("cuda", "cpu"):
            raise ValueError(f"device must be 'cuda' or 'cpu', got {self.device!r}")

        for attr in ("pipeline_model", "voice_label_prefix", "unknown_speaker_label"):
            normalized = _require_non_empty_str(getattr(self, attr), attr)
            if normalized != getattr(self, attr):
                object.__setattr__(self, attr, normalized)

        if self.embedding_model is not None:
            if not isinstance(self.embedding_model, str):
                raise ValueError("embedding_model must be a string or None")
            stripped_embedding = self.embedding_model.strip()
            object.__setattr__(self, "embedding_model", stripped_embedding or None)

        if self.hf_token is not None:
            if isinstance(self.hf_token, SecretStr):
                raw_token = self.hf_token.get_secret_value().strip()
                object.__setattr__(self, "hf_token", SecretStr(raw_token) if raw_token else None)
            elif isinstance(self.hf_token, str):
                raw_token = self.hf_token.strip()
                object.__setattr__(self, "hf_token", SecretStr(raw_token) if raw_token else None)
            else:
                raise ValueError(
                    f"hf_token must be a string, SecretStr, or None, "
                    f"got {type(self.hf_token).__name__}"
                )

        _require_finite(self.similarity_threshold, "similarity_threshold")
        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError(
                f"similarity_threshold must be between 0.0 and 1.0, got {self.similarity_threshold}"
            )

        _require_finite(self.min_embedding_duration_s, "min_embedding_duration_s")
        if self.min_embedding_duration_s < 0.0:
            raise ValueError(
                f"min_embedding_duration_s must be >= 0.0, got {self.min_embedding_duration_s}"
            )

        _require_finite(self.min_new_voice_duration_s, "min_new_voice_duration_s")
        if self.min_new_voice_duration_s < 0.0:
            raise ValueError(
                f"min_new_voice_duration_s must be >= 0.0, got {self.min_new_voice_duration_s}"
            )

        _require_finite(
            self.short_segment_similarity_threshold,
            "short_segment_similarity_threshold",
        )
        if not (0.0 <= self.short_segment_similarity_threshold <= 1.0):
            raise ValueError(
                "short_segment_similarity_threshold must be between 0.0 and 1.0, "
                f"got {self.short_segment_similarity_threshold}"
            )

        _require_int(
            self.new_voice_confirmation_count,
            "new_voice_confirmation_count",
            minimum=1,
        )

        _require_finite(
            self.instant_new_voice_similarity_threshold,
            "instant_new_voice_similarity_threshold",
        )
        if not (0.0 <= self.instant_new_voice_similarity_threshold <= 1.0):
            raise ValueError(
                "instant_new_voice_similarity_threshold must be between 0.0 and 1.0, "
                f"got {self.instant_new_voice_similarity_threshold}"
            )

        _require_finite(
            self.instant_new_voice_duration_s,
            "instant_new_voice_duration_s",
        )
        if self.instant_new_voice_duration_s < 0.0:
            raise ValueError(
                "instant_new_voice_duration_s must be >= 0.0, "
                f"got {self.instant_new_voice_duration_s}"
            )

        if not isinstance(self.use_vad_for_embeddings, bool):
            raise ValueError(
                "use_vad_for_embeddings must be a bool, "
                f"got {type(self.use_vad_for_embeddings).__name__}"
            )

        _require_int(self.sample_rate, "sample_rate", minimum=1)

        if self.cache_dir is not None and not isinstance(self.cache_dir, Path):
            object.__setattr__(self, "cache_dir", Path(self.cache_dir))

    @property
    def has_hf_token(self) -> bool:
        """Return True when a non-empty Hugging Face token is configured."""
        return bool(self.hf_token and self.hf_token.get_secret_value().strip())

    def get_hf_token(self) -> str | None:
        """Return the raw Hugging Face token string, or None when unset."""
        if self.hf_token is None:
            return None
        value = self.hf_token.get_secret_value().strip()
        return value or None

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> DiarizationConfig:
        """Build a ``DiarizationConfig`` from application ``Settings`` with optional overrides."""
        params: dict[str, Any] = {
            "device": settings.device,
            "pipeline_model": settings.diarization_model,
            "embedding_model": settings.diarization_embedding_model,
            "hf_token": settings.hf_token,
            "similarity_threshold": settings.diarization_similarity_threshold,
            "min_new_voice_duration_s": settings.diarization_min_new_voice_duration_s,
            "short_segment_similarity_threshold": (
                settings.diarization_short_segment_similarity_threshold
            ),
            "new_voice_confirmation_count": settings.diarization_new_voice_confirmation_count,
            "instant_new_voice_similarity_threshold": (
                settings.diarization_instant_new_voice_similarity_threshold
            ),
            "instant_new_voice_duration_s": settings.diarization_instant_new_voice_duration_s,
        }
        params.update(overrides)
        return cls(**params)


@dataclass(frozen=True)
class ExtractedEmbedding:
    """Extracted speaker embedding along with active speech duration metadata."""

    embedding: np.ndarray
    raw_duration_s: float
    active_duration_s: float
    speech_source: Literal["vad", "rms"] = "vad"

    def __post_init__(self) -> None:
        unit = _normalize_unit_vector(self.embedding, "ExtractedEmbedding embedding")
        object.__setattr__(self, "embedding", unit)

        _require_finite(self.raw_duration_s, "raw_duration_s")
        if self.raw_duration_s < 0.0:
            raise ValueError(f"raw_duration_s must be >= 0.0, got {self.raw_duration_s}")

        _require_finite(self.active_duration_s, "active_duration_s")
        if self.active_duration_s < 0.0:
            raise ValueError(f"active_duration_s must be >= 0.0, got {self.active_duration_s}")

        if self.speech_source not in ("vad", "rms"):
            raise ValueError(
                f"speech_source must be 'vad' or 'rms', got {self.speech_source!r}"
            )


@dataclass(frozen=True)
class SpeakerTurn:
    """Single diarized speaker turn produced by running pyannote over an audio clip."""

    start_s: float
    end_s: float
    local_speaker: str
    embedding: np.ndarray | None = None

    def __post_init__(self) -> None:
        _require_finite(self.start_s, "start_s")
        _require_finite(self.end_s, "end_s")
        if self.start_s < 0.0:
            raise ValueError(f"start_s must be non-negative, got {self.start_s}")
        if self.end_s < self.start_s:
            raise ValueError(f"end_s ({self.end_s}) must be >= start_s ({self.start_s})")

        normalized_speaker = _require_non_empty_str(self.local_speaker, "local_speaker")
        if normalized_speaker != self.local_speaker:
            object.__setattr__(self, "local_speaker", normalized_speaker)

        if self.embedding is not None:
            unit = _normalize_unit_vector(self.embedding, "SpeakerTurn embedding")
            object.__setattr__(self, "embedding", unit)

    @property
    def duration_s(self) -> float:
        """Turn duration in seconds."""
        return self.end_s - self.start_s


@dataclass(frozen=True)
class VoiceProfile:
    """Registered voice profile storing a unit-normalized centroid and optional enrolled name."""

    voice_id: str
    centroid: np.ndarray
    display_name: str | None = None
    sample_count: int = 1
    total_speech_s: float = 0.0

    def __post_init__(self) -> None:
        normalized_id = _require_non_empty_str(self.voice_id, "voice_id")
        if normalized_id != self.voice_id:
            object.__setattr__(self, "voice_id", normalized_id)

        if self.display_name is not None:
            if not isinstance(self.display_name, str):
                raise ValueError("display_name must be a string or None")
            stripped_name = self.display_name.strip()
            object.__setattr__(self, "display_name", stripped_name or None)

        unit = _normalize_unit_vector(self.centroid, "VoiceProfile centroid")
        object.__setattr__(self, "centroid", unit)

        _require_int(self.sample_count, "sample_count", minimum=1)
        _require_finite(self.total_speech_s, "total_speech_s")
        if self.total_speech_s < 0.0:
            raise ValueError(f"total_speech_s must be non-negative, got {self.total_speech_s}")

    @property
    def speaker_name(self) -> str:
        """Return the enrolled display name when available, otherwise the voice ID."""
        return self.display_name or self.voice_id

    @property
    def is_enrolled(self) -> bool:
        """Return True when this voice has been manually associated with a speaker name."""
        return bool(self.display_name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this voice profile to a JSON-compatible dictionary."""
        return {
            "voice_id": self.voice_id,
            "display_name": self.display_name,
            "speaker_name": self.speaker_name,
            "is_enrolled": self.is_enrolled,
            "centroid": [float(v) for v in self.centroid.tolist()],
            "sample_count": self.sample_count,
            "total_speech_s": float(self.total_speech_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VoiceProfile:
        """Reconstruct a ``VoiceProfile`` from a serialized dictionary."""
        if not isinstance(data, Mapping):
            raise ValueError("VoiceProfile data must be a mapping")
        if "voice_id" not in data or "centroid" not in data:
            raise ValueError("VoiceProfile data must include 'voice_id' and 'centroid'")
        return cls(
            voice_id=data["voice_id"],
            display_name=data.get("display_name"),
            centroid=np.asarray(data["centroid"], dtype=np.float32),
            sample_count=data.get("sample_count", 1),
            total_speech_s=data.get("total_speech_s", 0.0),
        )


@dataclass(frozen=True)
class VoiceMatchResult:
    """Outcome of matching an embedding against registered voices."""

    voice_id: str
    speaker_name: str
    similarity: float | None
    is_new_voice: bool
    is_enrolled: bool
    sample_count: int
    centroid_updated: bool = True
    decision: str = "matched"

    def __post_init__(self) -> None:
        normalized_id = _require_non_empty_str(self.voice_id, "voice_id")
        if normalized_id != self.voice_id:
            object.__setattr__(self, "voice_id", normalized_id)

        normalized_speaker = _require_non_empty_str(self.speaker_name, "speaker_name")
        if normalized_speaker != self.speaker_name:
            object.__setattr__(self, "speaker_name", normalized_speaker)

        if self.similarity is not None:
            _require_finite(self.similarity, "similarity")
            if not (-1.0 <= self.similarity <= 1.0):
                raise ValueError(
                    f"similarity must be between -1.0 and 1.0, got {self.similarity}"
                )

        _require_int(self.sample_count, "sample_count", minimum=1)

        normalized_decision = _require_non_empty_str(self.decision, "decision")
        if normalized_decision != self.decision:
            object.__setattr__(self, "decision", normalized_decision)


@dataclass(frozen=True)
class DiarizedSegment:
    """Transcribed speech segment enriched with speaker identification metadata."""

    sequence: int
    t_ini: float
    t_fim: float
    text: str
    voice_id: str | None
    speaker_name: str
    similarity: float | None = None
    is_new_voice: bool = False
    is_enrolled: bool = False
    sample_rate: int = TARGET_SAMPLE_RATE
    language: str | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    inference_time_s: float = 0.0
    degraded: bool = False

    def __post_init__(self) -> None:
        _require_int(self.sequence, "sequence", minimum=0)
        _require_finite(self.t_ini, "t_ini")
        _require_finite(self.t_fim, "t_fim")
        _require_finite(self.inference_time_s, "inference_time_s")
        if self.t_ini < 0.0:
            raise ValueError(f"t_ini must be non-negative, got {self.t_ini}")
        if self.t_fim < self.t_ini:
            raise ValueError(f"t_fim ({self.t_fim}) must be >= t_ini ({self.t_ini})")
        if self.inference_time_s < 0.0:
            raise ValueError(
                f"inference_time_s must be non-negative, got {self.inference_time_s}"
            )
        if self.voice_id is not None:
            normalized_id = _require_non_empty_str(self.voice_id, "voice_id")
            if normalized_id != self.voice_id:
                object.__setattr__(self, "voice_id", normalized_id)

        normalized_speaker = _require_non_empty_str(self.speaker_name, "speaker_name")
        if normalized_speaker != self.speaker_name:
            object.__setattr__(self, "speaker_name", normalized_speaker)

        if self.similarity is not None:
            _require_finite(self.similarity, "similarity")
            if not (-1.0 <= self.similarity <= 1.0):
                raise ValueError(
                    f"similarity must be between -1.0 and 1.0, got {self.similarity}"
                )

        _require_int(self.sample_rate, "sample_rate", minimum=1)

    @property
    def texto(self) -> str:
        """Portuguese alias for ``text``."""
        return self.text

    @property
    def t_falante(self) -> str:
        """Portuguese alias for ``speaker_name``."""
        return self.speaker_name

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

    @classmethod
    def from_transcribed_segment(
        cls,
        segment: TranscribedSegment,
        *,
        voice_id: str | None,
        speaker_name: str,
        similarity: float | None = None,
        is_new_voice: bool = False,
        is_enrolled: bool = False,
        degraded: bool = False,
    ) -> DiarizedSegment:
        """Create a ``DiarizedSegment`` from a ``TranscribedSegment`` and speaker metadata."""
        return cls(
            sequence=segment.sequence,
            t_ini=segment.t_ini,
            t_fim=segment.t_fim,
            text=segment.text,
            voice_id=voice_id,
            speaker_name=speaker_name,
            similarity=similarity,
            is_new_voice=is_new_voice,
            is_enrolled=is_enrolled,
            sample_rate=segment.sample_rate,
            language=segment.language,
            avg_logprob=segment.avg_logprob,
            no_speech_prob=segment.no_speech_prob,
            inference_time_s=segment.inference_time_s,
            degraded=degraded,
        )

    def to_event_dict(self) -> dict[str, Any]:
        """Serialize this diarized segment for WebSocket streaming and UI consumption."""
        return {
            "type": "segment",
            "sequence": self.sequence,
            "t_ini": self.t_ini,
            "t_fim": self.t_fim,
            "duration_s": self.duration_s,
            "mm_ss": self.mm_ss,
            "formatted_timestamp": self.formatted_timestamp,
            "text": self.text,
            "texto": self.text,
            "voice_id": self.voice_id,
            "speaker_name": self.speaker_name,
            "t_falante": self.speaker_name,
            "similarity": self.similarity,
            "is_new_voice": self.is_new_voice,
            "is_enrolled": self.is_enrolled,
            "sample_rate": self.sample_rate,
            "language": self.language,
            "avg_logprob": self.avg_logprob,
            "no_speech_prob": self.no_speech_prob,
            "inference_time_s": self.inference_time_s,
            "degraded": self.degraded,
        }


@dataclass(frozen=True)
class VoiceDetectedEvent:
    """Emitted when a previously unseen speaker voice is detected in a session."""

    voice_id: str
    speaker_name: str
    segment_sequence: int
    t_ini: float
    t_fim: float
    sample_count: int = 1
    is_enrolled: bool = False

    def __post_init__(self) -> None:
        normalized_id = _require_non_empty_str(self.voice_id, "voice_id")
        if normalized_id != self.voice_id:
            object.__setattr__(self, "voice_id", normalized_id)

        normalized_speaker = _require_non_empty_str(self.speaker_name, "speaker_name")
        if normalized_speaker != self.speaker_name:
            object.__setattr__(self, "speaker_name", normalized_speaker)

        _require_int(self.segment_sequence, "segment_sequence", minimum=0)
        _require_finite(self.t_ini, "t_ini")
        _require_finite(self.t_fim, "t_fim")
        if self.t_ini < 0.0:
            raise ValueError(f"t_ini must be non-negative, got {self.t_ini}")
        if self.t_fim < self.t_ini:
            raise ValueError(f"t_fim ({self.t_fim}) must be >= t_ini ({self.t_ini})")
        _require_int(self.sample_count, "sample_count", minimum=1)

    def to_event_dict(self) -> dict[str, Any]:
        """Serialize this voice detection event for WebSocket streaming."""
        return {
            "type": "voice_detected",
            "voice_id": self.voice_id,
            "speaker_name": self.speaker_name,
            "segment_sequence": self.segment_sequence,
            "t_ini": self.t_ini,
            "t_fim": self.t_fim,
            "mm_ss": format_timestamp_mmss(self.t_ini),
            "sample_count": self.sample_count,
            "is_enrolled": self.is_enrolled,
        }


@dataclass(frozen=True)
class VoiceRenamedEvent:
    """Emitted when a voice is enrolled or renamed and past segments are retroactively updated."""

    voice_id: str
    previous_name: str
    new_name: str
    updated_segment_sequences: tuple[int, ...] = ()
    merged_from_voice_id: str | None = None
    merged_into_voice_id: str | None = None

    def __post_init__(self) -> None:
        normalized_id = _require_non_empty_str(self.voice_id, "voice_id")
        if normalized_id != self.voice_id:
            object.__setattr__(self, "voice_id", normalized_id)

        normalized_prev = _require_non_empty_str(self.previous_name, "previous_name")
        if normalized_prev != self.previous_name:
            object.__setattr__(self, "previous_name", normalized_prev)

        normalized_new = _require_non_empty_str(self.new_name, "new_name")
        if normalized_new != self.new_name:
            object.__setattr__(self, "new_name", normalized_new)

        seqs = tuple(self.updated_segment_sequences)
        for seq in seqs:
            _require_int(seq, "updated_segment_sequences item", minimum=0)
        if seqs is not self.updated_segment_sequences:
            object.__setattr__(self, "updated_segment_sequences", seqs)

        if (self.merged_from_voice_id is None) != (self.merged_into_voice_id is None):
            raise ValueError(
                "merged_from_voice_id and merged_into_voice_id must both be set or both be None"
            )
        if self.merged_from_voice_id is not None:
            normalized_from = _require_non_empty_str(
                self.merged_from_voice_id, "merged_from_voice_id"
            )
            if normalized_from != self.merged_from_voice_id:
                object.__setattr__(self, "merged_from_voice_id", normalized_from)
        if self.merged_into_voice_id is not None:
            normalized_into = _require_non_empty_str(
                self.merged_into_voice_id, "merged_into_voice_id"
            )
            if normalized_into != self.merged_into_voice_id:
                object.__setattr__(self, "merged_into_voice_id", normalized_into)

    @property
    def updated_count(self) -> int:
        """Number of historical segments retroactively updated by this rename."""
        return len(self.updated_segment_sequences)

    @property
    def is_merged(self) -> bool:
        """Return True when renaming merged a duplicate voice into an existing one."""
        return bool(self.merged_from_voice_id and self.merged_into_voice_id)

    def to_event_dict(self) -> dict[str, Any]:
        """Serialize this rename event for WebSocket streaming."""
        payload: dict[str, Any] = {
            "type": "voice_renamed",
            "voice_id": self.voice_id,
            "previous_name": self.previous_name,
            "new_name": self.new_name,
            "updated_segment_sequences": list(self.updated_segment_sequences),
            "updated_count": self.updated_count,
        }
        if self.is_merged:
            payload["merged"] = True
            payload["merged_from_voice_id"] = self.merged_from_voice_id
            payload["merged_into_voice_id"] = self.merged_into_voice_id
        return payload


@dataclass(frozen=True)
class DiarizationStatusEvent:
    """Emitted when the diarization runtime changes state (ready, degraded, or error)."""

    status: DiarizationStatusType
    device: DeviceType | None = None
    pipeline_model: str | None = None
    fell_back_to_cpu: bool = False
    error_code: str | None = None
    message: str = ""
    hint: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("ready", "degraded", "error"):
            raise ValueError(
                f"status must be 'ready', 'degraded', or 'error', got {self.status!r}"
            )
        if self.device is not None and self.device not in ("cuda", "cpu"):
            raise ValueError(f"device must be 'cuda', 'cpu', or None, got {self.device!r}")

    def to_event_dict(self) -> dict[str, Any]:
        """Serialize this status event for WebSocket streaming."""
        return {
            "type": "diarization_status",
            "status": self.status,
            "device": self.device,
            "pipeline_model": self.pipeline_model,
            "fell_back_to_cpu": self.fell_back_to_cpu,
            "error_code": self.error_code,
            "message": self.message,
            "hint": self.hint,
        }
