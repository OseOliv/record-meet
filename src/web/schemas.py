"""Pydantic schemas, domain exceptions and error sanitization for the FastAPI web layer."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from audio.models import AudioSinkInfo, AudioSourceInfo
from config import Settings
from diarization.models import VoiceProfile
from storage.models import (
    MeetingRecord,
    SegmentRecord,
    VoiceRecord,
    sanitize_error_message,
)


class RecordingState(StrEnum):
    """Lifecycle state of the local recording session."""

    IDLE = "idle"
    RECORDING = "recording"
    STOPPING = "stopping"
    ERROR = "error"


class WebError(RuntimeError):
    """Base domain exception for the FastAPI web and orchestration layer."""


class RecordingConflictError(WebError):
    """Raised when starting a recording while another recording is already active."""


class RecordingNotActiveError(WebError):
    """Raised when stopping a recording while no recording is active."""


class ServiceUnavailableError(WebError):
    """Raised when a required local dependency (PostgreSQL, PipeWire, etc.) is unavailable."""


class ResourceNotFoundError(WebError):
    """Raised when a requested meeting or voice does not exist."""


def sanitize_web_error(message: str, settings: Settings | None = None) -> str:
    """Redact credentials, database passwords and HF_TOKEN from error messages."""
    db_url = settings.database_url if settings is not None else None
    sanitized = sanitize_error_message(message, db_url)

    if settings is not None and settings.hf_token is not None:
        raw_token = settings.hf_token.get_secret_value().strip()
        if raw_token and raw_token in sanitized:
            sanitized = sanitized.replace(raw_token, "***")

    return sanitized


class StartRecordingRequest(BaseModel):
    """Optional JSON payload for ``POST /api/recordings/start``."""

    titulo: str | None = None
    title: str | None = None
    save_wav: bool | None = None
    capture_mic: bool | None = None

    def resolved_title(self) -> str | None:
        """Return trimmed ``titulo`` (or ``title`` fallback), or ``None`` if unset/blank."""
        for candidate in (self.titulo, self.title):
            if candidate is not None:
                stripped = candidate.strip()
                if stripped:
                    return stripped
        return None


class EnrollVoiceRequest(BaseModel):
    """JSON payload for enrolling or renaming a speaker voice."""

    name: str | None = None
    display_name: str | None = None

    @model_validator(mode="after")
    def _validate_non_empty_name(self) -> EnrollVoiceRequest:
        if not self.resolved_name:
            raise ValueError("Voice name must be a non-empty string.")
        return self

    @property
    def resolved_name(self) -> str:
        """Return the trimmed speaker name from ``name`` or ``display_name``."""
        for candidate in (self.name, self.display_name):
            if candidate is not None:
                stripped = candidate.strip()
                if stripped:
                    return stripped
        return ""


class SinkInfoResponse(BaseModel):
    """Serialized PipeWire Audio/Sink metadata."""

    node_id: int | None = None
    serial: str | None = None
    node_name: str
    description: str

    @classmethod
    def from_sink_info(cls, sink: AudioSinkInfo) -> SinkInfoResponse:
        """Build a response model from an ``AudioSinkInfo`` instance."""
        return cls(
            node_id=sink.node_id,
            serial=sink.serial,
            node_name=sink.node_name,
            description=sink.description,
        )


class SourceInfoResponse(BaseModel):
    """Serialized PipeWire Audio/Source metadata."""

    node_id: int | None = None
    serial: str | None = None
    node_name: str
    description: str

    @classmethod
    def from_source_info(cls, source: AudioSourceInfo) -> SourceInfoResponse:
        """Build a response model from an ``AudioSourceInfo`` instance."""
        return cls(
            node_id=source.node_id,
            serial=source.serial,
            node_name=source.node_name,
            description=source.description,
        )


class VoiceResponse(BaseModel):
    """Lightweight speaker voice representation (centroid vector intentionally omitted)."""

    voice_id: str
    display_name: str | None = None
    speaker_name: str
    is_enrolled: bool
    sample_count: int
    total_speech_s: float

    @classmethod
    def from_voice_record(cls, record: VoiceRecord) -> VoiceResponse:
        """Build a response model from a persisted ``VoiceRecord``."""
        return cls(
            voice_id=record.voice_id,
            display_name=record.display_name,
            speaker_name=record.speaker_name,
            is_enrolled=record.is_enrolled,
            sample_count=record.sample_count,
            total_speech_s=record.total_speech_s,
        )

    @classmethod
    def from_voice_profile(cls, profile: VoiceProfile) -> VoiceResponse:
        """Build a response model from an in-memory ``VoiceProfile``."""
        return cls(
            voice_id=profile.voice_id,
            display_name=profile.display_name,
            speaker_name=profile.speaker_name,
            is_enrolled=profile.is_enrolled,
            sample_count=profile.sample_count,
            total_speech_s=float(profile.total_speech_s),
        )


class SegmentResponse(BaseModel):
    """Serialized transcript segment."""

    id: int
    meeting_id: int
    t_ini: float
    t_fim: float | None = None
    mm_ss: str
    formatted_timestamp: str
    voice_id: str | None = None
    speaker_name: str
    t_falante: str
    texto: str
    text: str

    @classmethod
    def from_segment_record(cls, record: SegmentRecord) -> SegmentResponse:
        """Build a response model from a persisted ``SegmentRecord``."""
        return cls(
            id=record.id,
            meeting_id=record.meeting_id,
            t_ini=record.t_ini,
            t_fim=record.t_fim,
            mm_ss=record.mm_ss,
            formatted_timestamp=record.formatted_timestamp,
            voice_id=record.voice_id,
            speaker_name=record.speaker_name,
            t_falante=record.t_falante,
            texto=record.texto,
            text=record.text,
        )


class MeetingSummaryResponse(BaseModel):
    """Summary representation of a meeting without full transcript segments."""

    id: int
    data: datetime
    titulo: str
    wav_path: str | None = None
    segment_count: int
    voices: list[VoiceResponse] = Field(default_factory=list)

    @classmethod
    def from_meeting_record(cls, record: MeetingRecord) -> MeetingSummaryResponse:
        """Build a summary model from a ``MeetingRecord``."""
        count = record.segment_count if record.segment_count is not None else len(record.segments)
        return cls(
            id=record.id,
            data=record.data,
            titulo=record.titulo,
            wav_path=record.wav_path,
            segment_count=count,
            voices=[VoiceResponse.from_voice_record(voice) for voice in record.voices],
        )


class MeetingDetailResponse(MeetingSummaryResponse):
    """Detailed representation of a meeting including ordered transcript segments."""

    segments: list[SegmentResponse] = Field(default_factory=list)

    @classmethod
    def from_meeting_record(cls, record: MeetingRecord) -> MeetingDetailResponse:
        """Build a detail model from a ``MeetingRecord``."""
        count = record.segment_count if record.segment_count is not None else len(record.segments)
        return cls(
            id=record.id,
            data=record.data,
            titulo=record.titulo,
            wav_path=record.wav_path,
            segment_count=count,
            voices=[VoiceResponse.from_voice_record(voice) for voice in record.voices],
            segments=[SegmentResponse.from_segment_record(seg) for seg in record.segments],
        )


class MeetingListResponse(BaseModel):
    """Paginated list of meetings."""

    meetings: list[MeetingSummaryResponse]
    count: int


class StatusResponse(BaseModel):
    """Current server, inference device, diarization and recording session status."""

    state: RecordingState
    device: str
    requested_device: str
    fell_back_to_cpu: bool
    whisper_model: str
    whisper_compute_type: str
    diarization_status: str
    database_available: bool
    hf_token_configured: bool
    save_wav_default: bool
    capture_mic_default: bool = False
    capture_mic: bool = False
    mic_status: str = "disabled"
    mic_speaker_name: str = "Você"
    active_meeting: MeetingSummaryResponse | None = None
    started_at: datetime | None = None
    elapsed_s: float = 0.0
    sink: SinkInfoResponse | None = None
    source: SourceInfoResponse | None = None
    voices: list[VoiceResponse] = Field(default_factory=list)
    last_error: str | None = None


class RecordingActionResponse(BaseModel):
    """Response returned by ``POST /api/recordings/start`` and ``POST /api/recordings/stop``."""

    status: StatusResponse
    meeting: MeetingSummaryResponse


class VoiceEnrollmentResponse(BaseModel):
    """Response returned after enrolling or renaming a voice."""

    meeting_id: int
    voice_id: str
    previous_name: str
    display_name: str
    speaker_name: str
    is_enrolled: bool
    updated_segments: int
    merged: bool = False
    merged_from_voice_id: str | None = None
    merged_into_voice_id: str | None = None
    target_voice: VoiceResponse | None = None
