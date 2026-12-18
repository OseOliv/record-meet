"""Tests for centralized configuration (config)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config import (
    DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_DURATION_S,
    DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_SIMILARITY_THRESHOLD,
    DEFAULT_DIARIZATION_MIN_NEW_VOICE_DURATION_S,
    DEFAULT_DIARIZATION_NEW_VOICE_CONFIRMATION_COUNT,
    DEFAULT_DIARIZATION_SHORT_SEGMENT_SIMILARITY_THRESHOLD,
    DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD,
    Settings,
)


def _make_settings(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_cuda_defaults() -> None:
    settings = _make_settings()
    assert settings.device == "cuda"
    assert settings.whisper_model is None
    assert settings.whisper_compute_type is None
    assert settings.effective_whisper_model == "large-v3"
    assert settings.effective_whisper_compute_type == "float16"
    assert settings.whisper_language == "pt"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.data_dir == Path("./data")
    assert settings.save_wav is False
    assert settings.has_hf_token is False
    assert settings.diarization_model == "pyannote/speaker-diarization-3.1"
    assert settings.diarization_embedding_model is None
    assert settings.diarization_similarity_threshold == DEFAULT_DIARIZATION_SIMILARITY_THRESHOLD
    assert settings.diarization_similarity_threshold == 0.55
    assert (
        settings.diarization_min_new_voice_duration_s
        == DEFAULT_DIARIZATION_MIN_NEW_VOICE_DURATION_S
    )
    assert settings.diarization_min_new_voice_duration_s == 1.5
    assert (
        settings.diarization_short_segment_similarity_threshold
        == DEFAULT_DIARIZATION_SHORT_SEGMENT_SIMILARITY_THRESHOLD
    )
    assert settings.diarization_short_segment_similarity_threshold == 0.35
    assert (
        settings.diarization_new_voice_confirmation_count
        == DEFAULT_DIARIZATION_NEW_VOICE_CONFIRMATION_COUNT
    )
    assert settings.diarization_new_voice_confirmation_count == 2
    assert (
        settings.diarization_instant_new_voice_similarity_threshold
        == DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_SIMILARITY_THRESHOLD
    )
    assert settings.diarization_instant_new_voice_similarity_threshold == 0.25
    assert (
        settings.diarization_instant_new_voice_duration_s
        == DEFAULT_DIARIZATION_INSTANT_NEW_VOICE_DURATION_S
    )
    assert settings.diarization_instant_new_voice_duration_s == 3.0


def test_cpu_defaults() -> None:
    settings = _make_settings(device="cpu")
    assert settings.device == "cpu"
    assert settings.effective_whisper_model == "small"
    assert settings.effective_whisper_compute_type == "int8"


def test_empty_strings_normalized_to_none_and_fall_back_to_device_defaults() -> None:
    settings = _make_settings(
        device="cuda",
        whisper_model="   ",
        whisper_compute_type="",
        hf_token="  ",
        database_url="",
    )
    assert settings.whisper_model is None
    assert settings.whisper_compute_type is None
    assert settings.effective_whisper_model == "large-v3"
    assert settings.effective_whisper_compute_type == "float16"
    assert settings.hf_token is None
    assert settings.has_hf_token is False
    assert settings.database_url is None
    assert settings.has_database_url is False


def test_whitespace_database_url_normalized_to_none() -> None:
    settings = _make_settings(database_url="   ")
    assert settings.database_url is None
    assert settings.has_database_url is False


def test_env_vars_and_env_file_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "DEVICE=cpu",
                "WHISPER_MODEL=medium",
                "WHISPER_COMPUTE_TYPE=int8_float32",
                "WHISPER_LANGUAGE=en",
                "HOST=0.0.0.0",
                "PORT=9001",
                "DATA_DIR=/tmp/rm-data",
                "SAVE_WAV=true",
                "HF_TOKEN=hf_env_file_secret",
                "DATABASE_URL=postgresql://user:pass@localhost:5432/db",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("DEVICE", raising=False)
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.delenv("WHISPER_COMPUTE_TYPE", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    settings = Settings(_env_file=env_file)
    assert settings.device == "cpu"
    assert settings.effective_whisper_model == "medium"
    assert settings.effective_whisper_compute_type == "int8_float32"
    assert settings.whisper_language == "en"
    assert settings.host == "0.0.0.0"
    assert settings.port == 9001
    assert settings.data_dir == Path("/tmp/rm-data")
    assert settings.save_wav is True
    assert settings.has_hf_token is True
    assert settings.has_database_url is True
    assert settings.database_url is not None
    assert settings.database_url.get_secret_value() == "postgresql://user:pass@localhost:5432/db"


def test_cli_overrides_preserve_device_default_resolution() -> None:
    base = _make_settings(device="cuda")
    overridden = base.with_overrides(device="cpu", port=8080, host="0.0.0.0")
    assert overridden.device == "cpu"
    assert overridden.effective_whisper_model == "small"
    assert overridden.effective_whisper_compute_type == "int8"
    assert overridden.port == 8080
    assert overridden.host == "0.0.0.0"

    explicit = overridden.with_overrides(whisper_model="base", whisper_compute_type="float32")
    assert explicit.effective_whisper_model == "base"
    assert explicit.effective_whisper_compute_type == "float32"


def test_invalid_port_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        _make_settings(port=70000)


def test_hf_token_never_leaks_in_repr_str_or_public_summary() -> None:
    secret = "hf_super_secret_token_123456789"
    settings = _make_settings(hf_token=secret)

    assert settings.has_hf_token is True
    assert secret not in repr(settings)
    assert secret not in str(settings)
    summary = settings.public_summary()
    assert summary["hf_token"] == "configured"
    assert all(secret not in value for value in summary.values())


def test_database_url_credentials_never_leak_in_repr_str_or_public_summary() -> None:
    db_secret = "TOPSECRET_DB_PASS"
    db_url = f"postgresql://user:{db_secret}@localhost:5432/record_meet"
    settings = _make_settings(database_url=db_url)

    assert settings.has_database_url is True
    assert db_secret not in repr(settings)
    assert db_secret not in str(settings)
    summary = settings.public_summary()
    assert summary["database_url"] == "configured"
    assert all(db_secret not in value for value in summary.values())


@pytest.mark.parametrize("field_name", ["host", "whisper_language", "diarization_model"])
def test_empty_or_whitespace_required_strings_rejected(field_name: str) -> None:
    with pytest.raises(ValidationError):
        _make_settings(**{field_name: "   "})
    with pytest.raises(ValidationError):
        _make_settings(**{field_name: ""})


def test_host_and_whisper_language_are_stripped() -> None:
    settings = _make_settings(
        host=" 0.0.0.0 ",
        whisper_language=" pt ",
        diarization_model=" pyannote/speaker-diarization-3.1 ",
        diarization_embedding_model="   ",
    )
    assert settings.host == "0.0.0.0"
    assert settings.whisper_language == "pt"
    assert settings.diarization_model == "pyannote/speaker-diarization-3.1"
    assert settings.diarization_embedding_model is None


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_diarization_similarity_threshold_rejected(threshold: float) -> None:
    with pytest.raises(ValidationError):
        _make_settings(diarization_similarity_threshold=threshold)


def test_diarization_fields_in_public_summary() -> None:
    settings = _make_settings(
        diarization_model="pyannote/speaker-diarization-3.1",
        diarization_similarity_threshold=0.78,
        diarization_min_new_voice_duration_s=1.8,
        diarization_short_segment_similarity_threshold=0.40,
        diarization_new_voice_confirmation_count=3,
        diarization_instant_new_voice_similarity_threshold=0.20,
        diarization_instant_new_voice_duration_s=3.5,
    )
    summary = settings.public_summary()
    assert summary["diarization_model"] == "pyannote/speaker-diarization-3.1"
    assert summary["diarization_similarity_threshold"] == "0.78"
    assert summary["diarization_min_new_voice_duration_s"] == "1.80"
    assert summary["diarization_short_segment_similarity_threshold"] == "0.40"
    assert summary["diarization_new_voice_confirmation_count"] == "3"
    assert summary["diarization_instant_new_voice_similarity_threshold"] == "0.20"
    assert summary["diarization_instant_new_voice_duration_s"] == "3.50"


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("diarization_min_new_voice_duration_s", -0.1),
        ("diarization_min_new_voice_duration_s", float("nan")),
        ("diarization_min_new_voice_duration_s", float("inf")),
        ("diarization_short_segment_similarity_threshold", -0.01),
        ("diarization_short_segment_similarity_threshold", 1.01),
        ("diarization_short_segment_similarity_threshold", float("nan")),
        ("diarization_new_voice_confirmation_count", 0),
        ("diarization_new_voice_confirmation_count", -1),
        ("diarization_instant_new_voice_similarity_threshold", -0.01),
        ("diarization_instant_new_voice_similarity_threshold", 1.01),
        ("diarization_instant_new_voice_similarity_threshold", float("inf")),
        ("diarization_instant_new_voice_duration_s", -0.5),
        ("diarization_instant_new_voice_duration_s", float("nan")),
        ("diarization_instant_new_voice_duration_s", float("inf")),
    ],
)
def test_invalid_diarization_guard_settings_rejected(field_name: str, value: object) -> None:
    with pytest.raises(ValidationError):
        _make_settings(**{field_name: value})


def test_mic_capture_defaults_validation_and_public_summary() -> None:
    defaults = _make_settings()
    assert defaults.capture_mic is False
    assert defaults.mic_speaker_name == "Você"

    custom = _make_settings(capture_mic=True, mic_speaker_name="  João  ")
    assert custom.capture_mic is True
    assert custom.mic_speaker_name == "João"
    summary = custom.public_summary()
    assert summary["capture_mic"] == "true"
    assert summary["mic_speaker_name"] == "João"

    with pytest.raises(ValidationError):
        _make_settings(mic_speaker_name="   ")
    with pytest.raises(ValidationError):
        _make_settings(mic_speaker_name="")
