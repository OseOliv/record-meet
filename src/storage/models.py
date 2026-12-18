"""Domain models, database configuration, URL sanitization and exceptions for storage."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, quote, unquote, urlsplit

import numpy as np
from pydantic import SecretStr
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from diarization.models import VoiceProfile
from transcription.models import format_timestamp_mmss

if TYPE_CHECKING:
    from config import Settings

SUPPORTED_POSTGRES_SCHEMES = frozenset({"postgresql", "postgres", "postgresql+psycopg"})
_URL_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/\s@]+:)([^@\s/]+)(@)")
_QUERY_PASSWORD_RE = re.compile(r"([?&]password=)([^&#\s]+)", re.IGNORECASE)


class StorageError(RuntimeError):
    """Base exception for PostgreSQL persistence and export errors."""


class StorageConfigurationError(StorageError):
    """Raised when database configuration or DATABASE_URL is missing or invalid."""


class DatabaseConnectionError(StorageError):
    """Raised when connecting to or querying PostgreSQL fails."""


class MigrationError(StorageError):
    """Raised when executing Alembic database migrations fails."""


class MeetingNotFoundError(StorageError):
    """Raised when a requested meeting does not exist in PostgreSQL."""


def _unwrap_secret(raw_value: str | SecretStr) -> str:
    if isinstance(raw_value, SecretStr):
        return raw_value.get_secret_value()
    if isinstance(raw_value, str):
        return raw_value
    raise StorageConfigurationError(
        f"DATABASE_URL must be a string or SecretStr, got {type(raw_value).__name__}."
    )


def _append_secret_variants(secrets: list[str], raw_secret: str) -> None:
    if not raw_secret:
        return
    secrets.append(raw_secret)
    unquoted = unquote(raw_secret)
    if unquoted:
        secrets.append(unquoted)
        requoted = quote(unquoted, safe="")
        if requoted:
            secrets.append(requoted)


def _extract_url_secrets(raw_url: str | SecretStr | None) -> tuple[str, ...]:
    if raw_url is None:
        return ()
    try:
        text = _unwrap_secret(raw_url).strip()
    except StorageConfigurationError:
        return ()
    if not text:
        return ()

    secrets: list[str] = []

    try:
        parsed = make_url(text)
        if parsed.password:
            _append_secret_variants(secrets, parsed.password)
        for key, value in parsed.query.items():
            if key.lower() == "password":
                values = value if isinstance(value, tuple) else (value,)
                for item in values:
                    _append_secret_variants(secrets, item)
    except Exception:
        pass

    try:
        split = urlsplit(text)
        if split.password:
            _append_secret_variants(secrets, split.password)
        for key, value in parse_qsl(split.query, keep_blank_values=True):
            if key.lower() == "password":
                _append_secret_variants(secrets, value)
    except Exception:
        pass

    for match in _URL_CREDENTIALS_RE.finditer(text):
        _append_secret_variants(secrets, match.group(2))

    for match in _QUERY_PASSWORD_RE.finditer(text):
        _append_secret_variants(secrets, match.group(2))

    # Sort longest first so partial overlaps are redacted cleanly.
    unique = {s for s in secrets if s and s != "***"}
    return tuple(sorted(unique, key=len, reverse=True))


def sanitize_database_url(raw_url: str | SecretStr) -> str:
    """Return a log-safe representation of ``raw_url`` with any password redacted."""
    text = _unwrap_secret(raw_url).strip()
    if not text:
        return "<empty>"

    try:
        parsed = make_url(text)
        if any(key.lower() == "password" for key in parsed.query):
            redacted_query: dict[str, str | tuple[str, ...]] = {
                key: ("***" if key.lower() == "password" else value)
                for key, value in parsed.query.items()
            }
            parsed = parsed.set(query=redacted_query)
        return parsed.render_as_string(hide_password=True)
    except Exception:
        redacted = _URL_CREDENTIALS_RE.sub(r"\1***\3", text)
        redacted = _QUERY_PASSWORD_RE.sub(r"\1***", redacted)
        for secret in _extract_url_secrets(text):
            redacted = redacted.replace(secret, "***")
        return redacted


def sanitize_error_message(
    message: str,
    *urls_or_secrets: str | SecretStr | None,
) -> str:
    """Redact any embedded credentials or URL passwords from an error message."""
    sanitized = _URL_CREDENTIALS_RE.sub(r"\1***\3", message)
    sanitized = _QUERY_PASSWORD_RE.sub(r"\1***", sanitized)
    secrets: list[str] = []
    for item in urls_or_secrets:
        secrets.extend(_extract_url_secrets(item))

    for secret in sorted(set(secrets), key=len, reverse=True):
        if secret in sanitized:
            sanitized = sanitized.replace(secret, "***")
    return sanitized


def normalize_database_url(raw_url: str | SecretStr) -> str:
    """Validate and normalize a PostgreSQL URL to use the ``postgresql+psycopg`` driver."""
    text = _unwrap_secret(raw_url).strip()
    if not text:
        raise StorageConfigurationError(
            "DATABASE_URL is empty. Configure a PostgreSQL URL (see .env.example)."
        )

    if "://" not in text:
        raise StorageConfigurationError(
            "DATABASE_URL must be a valid PostgreSQL URL (e.g. "
            "'postgresql://user:pass@localhost:5432/record_meet')."
        )

    scheme = text.split("://", 1)[0].strip().lower()
    if scheme not in SUPPORTED_POSTGRES_SCHEMES:
        if scheme.startswith("postgresql+"):
            raise StorageConfigurationError(
                f"Unsupported PostgreSQL driver '{scheme}'. "
                "Use 'postgresql://', 'postgres://', or 'postgresql+psycopg://'."
            )
        raise StorageConfigurationError(
            f"Unsupported database scheme '{scheme}'. "
            "Record Meet requires PostgreSQL ('postgresql://', 'postgres://', "
            "or 'postgresql+psycopg://')."
        )

    try:
        parsed = make_url(text)
    except (ArgumentError, ValueError) as exc:
        detail = sanitize_error_message(str(exc), text)
        raise StorageConfigurationError(
            f"Invalid PostgreSQL DATABASE_URL: {detail}"
        ) from None

    if not parsed.database:
        raise StorageConfigurationError(
            "DATABASE_URL must include a database name "
            "(e.g. 'postgresql://user:pass@localhost:5432/record_meet')."
        )

    normalized = parsed.set(drivername="postgresql+psycopg")
    return normalized.render_as_string(hide_password=False)


def _require_int(value: int, name: str, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _require_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class DatabaseConfig:
    """Validated PostgreSQL connection and pool settings."""

    database_url: SecretStr
    connect_timeout_s: int = 5
    pool_size: int = 5
    max_overflow: int = 10
    pool_pre_ping: bool = True
    echo: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.database_url, str):
            raw = self.database_url.strip()
            object.__setattr__(self, "database_url", SecretStr(raw))
        elif isinstance(self.database_url, SecretStr):
            raw = self.database_url.get_secret_value().strip()
            if raw != self.database_url.get_secret_value():
                object.__setattr__(self, "database_url", SecretStr(raw))
        else:
            raise StorageConfigurationError(
                f"database_url must be a string or SecretStr, "
                f"got {type(self.database_url).__name__}."
            )

        # Validate early so invalid schemes/drivers fail before engine creation.
        normalize_database_url(self.database_url)

        _require_int(self.connect_timeout_s, "connect_timeout_s", minimum=1)
        _require_int(self.pool_size, "pool_size", minimum=1)
        _require_int(self.max_overflow, "max_overflow", minimum=0)

    def normalized_url(self) -> str:
        """Return the normalized ``postgresql+psycopg://`` connection string."""
        return normalize_database_url(self.database_url)

    @property
    def safe_url(self) -> str:
        """Return the normalized connection URL with credentials redacted."""
        return sanitize_database_url(self.normalized_url())

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> DatabaseConfig:
        """Build a ``DatabaseConfig`` from application ``Settings`` with optional overrides."""
        params: dict[str, Any] = {}
        if "database_url" not in overrides:
            if not settings.has_database_url or settings.database_url is None:
                raise StorageConfigurationError(
                    "DATABASE_URL is not configured. Set DATABASE_URL in .env "
                    "(see .env.example) to enable PostgreSQL persistence."
                )
            params["database_url"] = settings.database_url
        params.update(overrides)
        return cls(**params)

    def __repr__(self) -> str:
        return (
            f"DatabaseConfig(safe_url={self.safe_url!r}, "
            f"connect_timeout_s={self.connect_timeout_s!r}, "
            f"pool_size={self.pool_size!r}, "
            f"max_overflow={self.max_overflow!r}, "
            f"pool_pre_ping={self.pool_pre_ping!r}, "
            f"echo={self.echo!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


@dataclass(frozen=True)
class SegmentRecord:
    """Immutable domain DTO representing a persisted transcript segment."""

    id: int
    meeting_id: int
    t_ini: float
    t_falante: str
    texto: str
    t_fim: float | None = None
    voice_id: str | None = None

    def __post_init__(self) -> None:
        _require_int(self.id, "id", minimum=1)
        _require_int(self.meeting_id, "meeting_id", minimum=1)
        _require_finite(self.t_ini, "t_ini")
        if self.t_ini < 0.0:
            raise ValueError(f"t_ini must be non-negative, got {self.t_ini}")
        object.__setattr__(self, "t_ini", float(self.t_ini))

        if self.t_fim is not None:
            _require_finite(self.t_fim, "t_fim")
            if self.t_fim < self.t_ini:
                raise ValueError(f"t_fim ({self.t_fim}) must be >= t_ini ({self.t_ini})")
            object.__setattr__(self, "t_fim", float(self.t_fim))

        normalized_speaker = _require_non_empty_str(self.t_falante, "t_falante")
        if normalized_speaker != self.t_falante:
            object.__setattr__(self, "t_falante", normalized_speaker)

        if not isinstance(self.texto, str):
            raise ValueError(f"texto must be a string, got {type(self.texto).__name__}")

        if self.voice_id is not None:
            if not isinstance(self.voice_id, str):
                raise ValueError("voice_id must be a string or None")
            stripped_voice = self.voice_id.strip()
            object.__setattr__(self, "voice_id", stripped_voice or None)

    @property
    def speaker_name(self) -> str:
        """English alias for ``t_falante``."""
        return self.t_falante

    @property
    def text(self) -> str:
        """English alias for ``texto``."""
        return self.texto

    @property
    def mm_ss(self) -> str:
        """Start timestamp formatted as ``MM:SS``."""
        return format_timestamp_mmss(self.t_ini)

    @property
    def formatted_timestamp(self) -> str:
        """Start timestamp formatted as ``[MM:SS]``."""
        return f"[{self.mm_ss}]"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this segment to a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "meeting_id": self.meeting_id,
            "t_ini": self.t_ini,
            "t_fim": self.t_fim,
            "voice_id": self.voice_id,
            "t_falante": self.t_falante,
            "speaker_name": self.speaker_name,
            "texto": self.texto,
            "text": self.text,
            "mm_ss": self.mm_ss,
            "formatted_timestamp": self.formatted_timestamp,
        }


@dataclass(frozen=True)
class VoiceRecord:
    """Immutable domain DTO representing a persisted speaker voice in a meeting."""

    id: int
    meeting_id: int
    voice_id: str
    display_name: str | None = None
    centroid: tuple[float, ...] | None = None
    sample_count: int = 1
    total_speech_s: float = 0.0

    def __post_init__(self) -> None:
        _require_int(self.id, "id", minimum=1)
        _require_int(self.meeting_id, "meeting_id", minimum=1)

        normalized_id = _require_non_empty_str(self.voice_id, "voice_id")
        if normalized_id != self.voice_id:
            object.__setattr__(self, "voice_id", normalized_id)

        if self.display_name is not None:
            if not isinstance(self.display_name, str):
                raise ValueError("display_name must be a string or None")
            stripped_name = self.display_name.strip()
            object.__setattr__(self, "display_name", stripped_name or None)

        if self.centroid is not None:
            if isinstance(self.centroid, np.ndarray):
                raw_values: Sequence[Any] = self.centroid.tolist()
            elif isinstance(self.centroid, Sequence) and not isinstance(
                self.centroid, (str, bytes)
            ):
                raw_values = self.centroid
            else:
                raise ValueError("centroid must be a sequence of finite floats or None")

            if len(raw_values) == 0:
                raise ValueError("centroid must not be empty when provided")

            cleaned: list[float] = []
            for value in raw_values:
                _require_finite(value, "centroid element")
                cleaned.append(float(value))
            object.__setattr__(self, "centroid", tuple(cleaned))

        _require_int(self.sample_count, "sample_count", minimum=1)
        _require_finite(self.total_speech_s, "total_speech_s")
        if self.total_speech_s < 0.0:
            raise ValueError(f"total_speech_s must be non-negative, got {self.total_speech_s}")
        object.__setattr__(self, "total_speech_s", float(self.total_speech_s))

    @property
    def speaker_name(self) -> str:
        """Return enrolled ``display_name`` when set, otherwise ``voice_id``."""
        return self.display_name or self.voice_id

    @property
    def is_enrolled(self) -> bool:
        """Return True when this voice has a custom display name."""
        return bool(self.display_name)

    def to_voice_profile(self) -> VoiceProfile:
        """Convert this record into a diarization ``VoiceProfile`` when centroid is available."""
        if self.centroid is None:
            raise ValueError(
                f"VoiceRecord '{self.voice_id}' has no centroid and cannot be converted "
                "to a VoiceProfile."
            )
        return VoiceProfile(
            voice_id=self.voice_id,
            centroid=np.asarray(self.centroid, dtype=np.float32),
            display_name=self.display_name,
            sample_count=self.sample_count,
            total_speech_s=self.total_speech_s,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this voice record to a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "meeting_id": self.meeting_id,
            "voice_id": self.voice_id,
            "display_name": self.display_name,
            "speaker_name": self.speaker_name,
            "is_enrolled": self.is_enrolled,
            "centroid": list(self.centroid) if self.centroid is not None else None,
            "sample_count": self.sample_count,
            "total_speech_s": self.total_speech_s,
        }


@dataclass(frozen=True)
class VoiceRenameResult:
    """Outcome of renaming or automatically merging a persisted speaker voice."""

    meeting_id: int
    voice: VoiceRecord
    previous_name: str
    updated_segments: int
    merged: bool = False
    merged_from_voice_id: str | None = None
    merged_into_voice_id: str | None = None

    def __post_init__(self) -> None:
        _require_int(self.meeting_id, "meeting_id", minimum=1)
        if not isinstance(self.voice, VoiceRecord):
            raise ValueError(f"voice must be a VoiceRecord, got {type(self.voice).__name__}")
        normalized_prev = _require_non_empty_str(self.previous_name, "previous_name")
        if normalized_prev != self.previous_name:
            object.__setattr__(self, "previous_name", normalized_prev)
        _require_int(self.updated_segments, "updated_segments", minimum=0)
        if self.merged:
            normalized_from = _require_non_empty_str(
                self.merged_from_voice_id or "", "merged_from_voice_id"
            )
            normalized_into = _require_non_empty_str(
                self.merged_into_voice_id or "", "merged_into_voice_id"
            )
            object.__setattr__(self, "merged_from_voice_id", normalized_from)
            object.__setattr__(self, "merged_into_voice_id", normalized_into)


@dataclass(frozen=True)
class MeetingRecord:
    """Immutable domain DTO representing a persisted meeting with optional segments and voices."""

    id: int
    data: datetime
    titulo: str
    wav_path: str | None = None
    segments: tuple[SegmentRecord, ...] = ()
    voices: tuple[VoiceRecord, ...] = ()
    segment_count: int | None = None

    def __post_init__(self) -> None:
        _require_int(self.id, "id", minimum=1)
        if not isinstance(self.data, datetime):
            raise ValueError(f"data must be a datetime instance, got {type(self.data).__name__}")

        normalized_title = _require_non_empty_str(self.titulo, "titulo")
        if normalized_title != self.titulo:
            object.__setattr__(self, "titulo", normalized_title)

        if self.wav_path is not None:
            if not isinstance(self.wav_path, str):
                raise ValueError("wav_path must be a string or None")
            stripped_path = self.wav_path.strip()
            object.__setattr__(self, "wav_path", stripped_path or None)

        segments_tuple = tuple(self.segments)
        for segment in segments_tuple:
            if not isinstance(segment, SegmentRecord):
                raise ValueError(
                    f"segments items must be SegmentRecord, got {type(segment).__name__}"
                )
        if segments_tuple is not self.segments:
            object.__setattr__(self, "segments", segments_tuple)

        voices_tuple = tuple(self.voices)
        for voice in voices_tuple:
            if not isinstance(voice, VoiceRecord):
                raise ValueError(f"voices items must be VoiceRecord, got {type(voice).__name__}")
        if voices_tuple is not self.voices:
            object.__setattr__(self, "voices", voices_tuple)

        if self.segment_count is not None:
            _require_int(self.segment_count, "segment_count", minimum=0)

    def to_dict(
        self,
        *,
        include_segments: bool = True,
        include_voices: bool = False,
    ) -> dict[str, Any]:
        """Serialize this meeting to a JSON-compatible dictionary."""
        count = self.segment_count if self.segment_count is not None else len(self.segments)
        payload: dict[str, Any] = {
            "id": self.id,
            "data": self.data.isoformat(),
            "titulo": self.titulo,
            "wav_path": self.wav_path,
            "segment_count": count,
        }
        if include_segments:
            payload["segments"] = [segment.to_dict() for segment in self.segments]
        if include_voices:
            payload["voices"] = [voice.to_dict() for voice in self.voices]
        return payload
