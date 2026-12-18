"""Centralized application settings loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DeviceType = Literal["cuda", "cpu"]

DEVICE_DEFAULTS: dict[DeviceType, tuple[str, str]] = {
    "cuda": ("large-v3", "float16"),
    "cpu": ("small", "int8"),
}

DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD: float = 0.55
DEFAULT_DIARIZATION_MIN_NEW_VOICE_DURATION_S: float = 1.5
DEFAULT_DIARIZATION_SHORT_SEGMENT_SIMILARITY_THRESHOLD: float = 0.35
DEFAULT_DIARIZATION_NEW_VOICE_CONFIRMATION_COUNT: int = 2
DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_SIMILARITY_THRESHOLD: float = 0.25
DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_DURATION_S: float = 3.0


class Settings(BaseSettings):
    """Runtime configuration for Record Meet."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    device: DeviceType = "cuda"
    whisper_model: str | None = None
    whisper_compute_type: str | None = None
    whisper_language: str = Field(default="pt", min_length=1)
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    database_url: SecretStr | None = None
    data_dir: Path = Path("./data")
    save_wav: bool = False
    capture_mic: bool = False
    mic_speaker_name: str = Field(default="Você", min_length=1)
    hf_token: SecretStr | None = None
    diarization_model: str = Field(default="pyannote/speaker-diarization-3.1", min_length=1)
    diarization_embedding_model: str | None = None
    diarization_similarity_threshold: float = Field(
        default=DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    diarization_min_new_voice_duration_s: float = Field(
        default=DEFAULT_DIARIZATION_MIN_NEW_VOICE_DURATION_S,
        ge=0.0,
        allow_inf_nan=False,
    )
    diarization_short_segment_similarity_threshold: float = Field(
        default=DEFAULT_DIARIZATION_SHORT_SEGMENT_SIMILARITY_THRESHOLD,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    diarization_new_voice_confirmation_count: int = Field(
        default=DEFAULT_DIARIZATION_NEW_VOICE_CONFIRMATION_COUNT,
        ge=1,
    )
    diarization_instant_new_voice_similarity_threshold: float = Field(
        default=DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_SIMILARITY_THRESHOLD,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    diarization_instant_new_voice_duration_s: float = Field(
        default=DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_DURATION_S,
        ge=0.0,
        allow_inf_nan=False,
    )

    @field_validator("device", mode="before")
    @classmethod
    def _normalize_device(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator(
        "host",
        "whisper_language",
        "diarization_model",
        "mic_speaker_name",
        mode="before",
    )
    @classmethod
    def _strip_required_str(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator(
        "whisper_model",
        "whisper_compute_type",
        "diarization_embedding_model",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("hf_token", "database_url", mode="before")
    @classmethod
    def _normalize_secret(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, SecretStr):
            raw = value.get_secret_value().strip()
            return SecretStr(raw) if raw else None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @property
    def effective_whisper_model(self) -> str:
        """Return configured Whisper model or the default for the active device."""
        if self.whisper_model:
            return self.whisper_model
        return DEVICE_DEFAULTS[self.device][0]

    @property
    def effective_whisper_compute_type(self) -> str:
        """Return configured compute type or the default for the active device."""
        if self.whisper_compute_type:
            return self.whisper_compute_type
        return DEVICE_DEFAULTS[self.device][1]

    @property
    def has_hf_token(self) -> bool:
        """Return True when HF_TOKEN is configured with a non-empty value."""
        return bool(self.hf_token and self.hf_token.get_secret_value().strip())

    @property
    def has_database_url(self) -> bool:
        """Return True when DATABASE_URL is configured with a non-empty value."""
        return bool(self.database_url and self.database_url.get_secret_value().strip())

    def with_overrides(
        self,
        *,
        device: DeviceType | None = None,
        host: str | None = None,
        port: int | None = None,
        whisper_model: str | None = None,
        whisper_compute_type: str | None = None,
    ) -> Settings:
        """Return a new validated Settings instance with non-None CLI overrides applied."""
        updates: dict[str, Any] = {}
        if device is not None:
            updates["device"] = device
        if host is not None:
            updates["host"] = host
        if port is not None:
            updates["port"] = port
        if whisper_model is not None:
            updates["whisper_model"] = whisper_model
        if whisper_compute_type is not None:
            updates["whisper_compute_type"] = whisper_compute_type
        if not updates:
            return self
        data = self.model_dump()
        data.update(updates)
        return Settings.model_validate(data)

    def public_summary(self) -> dict[str, str]:
        """Return safe-to-print configuration values without exposing secrets."""
        return {
            "device": self.device,
            "whisper_model": self.effective_whisper_model,
            "whisper_compute_type": self.effective_whisper_compute_type,
            "whisper_language": self.whisper_language,
            "diarization_model": self.diarization_model,
            "diarization_similarity_threshold": f"{self.diarization_similarity_threshold:.2f}",
            "diarization_min_new_voice_duration_s": (
                f"{self.diarization_min_new_voice_duration_s:.2f}"
            ),
            "diarization_short_segment_similarity_threshold": (
                f"{self.diarization_short_segment_similarity_threshold:.2f}"
            ),
            "diarization_new_voice_confirmation_count": str(
                self.diarization_new_voice_confirmation_count
            ),
            "diarization_instant_new_voice_similarity_threshold": (
                f"{self.diarization_instant_new_voice_similarity_threshold:.2f}"
            ),
            "diarization_instant_new_voice_duration_s": (
                f"{self.diarization_instant_new_voice_duration_s:.2f}"
            ),
            "host": self.host,
            "port": str(self.port),
            "data_dir": str(self.data_dir),
            "save_wav": str(self.save_wav).lower(),
            "capture_mic": str(self.capture_mic).lower(),
            "mic_speaker_name": self.mic_speaker_name,
            "hf_token": "configured" if self.has_hf_token else "not set",
            "database_url": "configured" if self.has_database_url else "not set",
        }
