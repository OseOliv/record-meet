"""Unit tests for storage domain models, URL normalization and credential sanitization."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
from pydantic import SecretStr

from config import Settings
from storage.models import (
    DatabaseConfig,
    MeetingRecord,
    SegmentRecord,
    StorageConfigurationError,
    VoiceRecord,
    normalize_database_url,
    sanitize_database_url,
    sanitize_error_message,
)


def _settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "postgresql://user:pass@localhost:5432/record_meet",
            "postgresql+psycopg://user:pass@localhost:5432/record_meet",
        ),
        (
            "postgres://user:pass@127.0.0.1:5432/record_meet",
            "postgresql+psycopg://user:pass@127.0.0.1:5432/record_meet",
        ),
        (
            "postgresql+psycopg://user:pass@localhost:5432/record_meet",
            "postgresql+psycopg://user:pass@localhost:5432/record_meet",
        ),
        (
            SecretStr("  postgresql://user:pass@localhost:5432/record_meet  "),
            "postgresql+psycopg://user:pass@localhost:5432/record_meet",
        ),
    ],
)
def test_normalize_database_url_accepts_postgres_schemes(
    raw_url: str | SecretStr,
    expected: str,
) -> None:
    assert normalize_database_url(raw_url) == expected


@pytest.mark.parametrize(
    "invalid_url",
    [
        "",
        "   ",
        "not-a-url",
        "sqlite:///tmp/record_meet.db",
        "mysql://user:topsecret123@localhost/record_meet",
        "postgresql+asyncpg://user:topsecret123@localhost:5432/record_meet",
        "postgresql+psycopg2://user:topsecret123@localhost:5432/record_meet",
        "postgresql://user:topsecret123@localhost:5432/",
    ],
)
def test_normalize_database_url_rejects_invalid_and_hides_credentials(invalid_url: str) -> None:
    with pytest.raises(StorageConfigurationError) as exc_info:
        normalize_database_url(invalid_url)
    assert "topsecret123" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_sanitize_database_url_and_error_message_redact_passwords() -> None:
    secret = "SuperS3cr3t!Pass"
    url = "postgresql://record_meet:SuperS3cr3t%21Pass@127.0.0.1:5432/record_meet"

    safe = sanitize_database_url(url)
    assert secret not in safe
    assert "SuperS3cr3t%21Pass" not in safe
    assert "127.0.0.1:5432/record_meet" in safe

    raw_error = (
        f"connection failed for {url}: password authentication failed for '{secret}' "
        "or 'SuperS3cr3t%21Pass'"
    )
    sanitized = sanitize_error_message(raw_error, url)
    assert secret not in sanitized
    assert "SuperS3cr3t%21Pass" not in sanitized
    assert "***" in sanitized


def test_sanitize_query_string_password_is_redacted_everywhere() -> None:
    secret = "QuerySecret!99"
    encoded = "QuerySecret%2199"
    url = f"postgresql://record_meet@127.0.0.1:5432/record_meet?sslmode=disable&password={encoded}"

    safe = sanitize_database_url(url)
    assert secret not in safe
    assert encoded not in safe
    assert "password=***" in safe or "password=%2A%2A%2A" in safe
    assert "sslmode=disable" in safe

    config = DatabaseConfig(database_url=SecretStr(url))
    assert secret not in config.safe_url
    assert encoded not in config.safe_url
    assert secret not in repr(config)

    raw_error = f"connection failed for {url} (detail: '{secret}')"
    sanitized = sanitize_error_message(raw_error, url)
    assert secret not in sanitized
    assert encoded not in sanitized
    assert "***" in sanitized


def test_database_config_from_settings_and_repr_hide_password() -> None:
    secret = "VerySecretPgPass99"
    settings = _settings(database_url=f"postgresql://rm:{secret}@127.0.0.1:5432/record_meet")

    config = DatabaseConfig.from_settings(settings, connect_timeout_s=8, pool_size=3)
    assert config.connect_timeout_s == 8
    assert config.pool_size == 3
    assert config.normalized_url().startswith("postgresql+psycopg://")
    assert secret not in config.safe_url
    assert secret not in repr(config)
    assert secret not in str(config)


def test_database_config_from_settings_missing_url_raises_with_hint() -> None:
    settings = _settings(database_url=None)
    with pytest.raises(StorageConfigurationError) as exc_info:
        DatabaseConfig.from_settings(settings)
    assert ".env.example" in str(exc_info.value)


def test_database_config_validates_pool_and_timeout_bounds() -> None:
    url = "postgresql://rm:pass@127.0.0.1:5432/record_meet"
    with pytest.raises(ValueError, match="connect_timeout_s"):
        DatabaseConfig(database_url=SecretStr(url), connect_timeout_s=0)
    with pytest.raises(ValueError, match="pool_size"):
        DatabaseConfig(database_url=SecretStr(url), pool_size=0)
    with pytest.raises(ValueError, match="max_overflow"):
        DatabaseConfig(database_url=SecretStr(url), max_overflow=-1)


def test_segment_record_properties_and_validation() -> None:
    seg = SegmentRecord(
        id=1,
        meeting_id=10,
        t_ini=125.4,
        t_fim=130.0,
        voice_id=" Voz 1 ",
        t_falante=" Maria ",
        texto="Olá, pessoal!",
    )
    assert seg.speaker_name == "Maria"
    assert seg.text == "Olá, pessoal!"
    assert seg.voice_id == "Voz 1"
    assert seg.mm_ss == "02:05"
    assert seg.formatted_timestamp == "[02:05]"
    payload = seg.to_dict()
    assert payload["t_falante"] == "Maria"
    assert payload["mm_ss"] == "02:05"

    with pytest.raises(ValueError, match="t_ini"):
        SegmentRecord(id=1, meeting_id=1, t_ini=-1.0, t_falante="Voz 1", texto="x")
    with pytest.raises(ValueError, match="t_fim"):
        SegmentRecord(id=1, meeting_id=1, t_ini=10.0, t_fim=5.0, t_falante="Voz 1", texto="x")


def test_voice_record_to_voice_profile_and_dict() -> None:
    voice = VoiceRecord(
        id=2,
        meeting_id=10,
        voice_id="Voz 1",
        display_name="João",
        centroid=(3.0, 4.0),
        sample_count=3,
        total_speech_s=12.5,
    )
    assert voice.speaker_name == "João"
    assert voice.is_enrolled is True

    profile = voice.to_voice_profile()
    assert profile.voice_id == "Voz 1"
    assert profile.display_name == "João"
    assert np.allclose(profile.centroid, np.array([0.6, 0.8], dtype=np.float32))
    assert voice.to_dict()["is_enrolled"] is True

    no_centroid = VoiceRecord(id=3, meeting_id=10, voice_id="Voz 2")
    assert no_centroid.speaker_name == "Voz 2"
    assert no_centroid.is_enrolled is False
    with pytest.raises(ValueError, match="no centroid"):
        no_centroid.to_voice_profile()


def test_meeting_record_to_dict() -> None:
    seg = SegmentRecord(id=1, meeting_id=5, t_ini=0.0, t_falante="Ana", texto="Bom dia")
    voice = VoiceRecord(id=1, meeting_id=5, voice_id="Voz 1", display_name="Ana")
    meeting = MeetingRecord(
        id=5,
        data=datetime(2026, 5, 10, 14, 30, tzinfo=UTC),
        titulo="Daily de Engenharia",
        wav_path="data/daily.wav",
        segments=(seg,),
        voices=(voice,),
    )
    payload = meeting.to_dict(include_segments=True, include_voices=True)
    assert payload["id"] == 5
    assert payload["segment_count"] == 1
    assert len(payload["segments"]) == 1
    assert len(payload["voices"]) == 1
