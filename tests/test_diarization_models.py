"""Tests for diarization data models, configuration, events and exceptions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import SecretStr

from config import Settings
from diarization.models import (
    DEFAULT_DIARIZATION_MODEL,
    DiarizationConfig,
    DiarizationDeviceResolution,
    DiarizationError,
    DiarizationLoadError,
    DiarizationStatusEvent,
    DiarizedSegment,
    EmbeddingExtractionError,
    ExtractedEmbedding,
    GatedModelAccessError,
    MissingHFTokenError,
    SpeakerTurn,
    VoiceDetectedEvent,
    VoiceMatchResult,
    VoiceNotFoundError,
    VoiceProfile,
    VoiceRenamedEvent,
)
from transcription.models import TranscribedSegment


class TestExceptionHierarchy:
    def test_all_diarization_errors_inherit_from_diarization_error_and_runtime_error(self) -> None:
        for exc_cls in (
            MissingHFTokenError,
            GatedModelAccessError,
            DiarizationLoadError,
            EmbeddingExtractionError,
            VoiceNotFoundError,
        ):
            assert issubclass(exc_cls, DiarizationError)
            assert issubclass(exc_cls, RuntimeError)


class TestDiarizationConfig:
    def test_defaults_and_from_settings(self, tmp_path: Path) -> None:
        secret = "hf_secret_should_never_leak_999"
        settings = Settings(
            _env_file=None,
            device="cpu",
            hf_token=secret,
            diarization_model="pyannote/speaker-diarization-3.1",
            diarization_embedding_model="pyannote/wespeaker-voxceleb-resnet34-LM",
            diarization_similarity_threshold=0.78,
            diarization_min_new_voice_duration_s=1.8,
            diarization_short_segment_similarity_threshold=0.40,
            diarization_new_voice_confirmation_count=3,
            diarization_instant_new_voice_similarity_threshold=0.22,
            diarization_instant_new_voice_duration_s=3.5,
        )
        cfg = DiarizationConfig.from_settings(settings, cache_dir=str(tmp_path))

        assert cfg.device == "cpu"
        assert cfg.pipeline_model == DEFAULT_DIARIZATION_MODEL
        assert cfg.embedding_model == "pyannote/wespeaker-voxceleb-resnet34-LM"
        assert cfg.similarity_threshold == 0.78
        assert cfg.min_new_voice_duration_s == 1.8
        assert cfg.short_segment_similarity_threshold == 0.40
        assert cfg.new_voice_confirmation_count == 3
        assert cfg.instant_new_voice_similarity_threshold == 0.22
        assert cfg.instant_new_voice_duration_s == 3.5
        assert cfg.use_vad_for_embeddings is True
        assert cfg.has_hf_token is True
        assert cfg.get_hf_token() == secret
        assert cfg.cache_dir == tmp_path
        assert secret not in repr(cfg)
        assert secret not in str(cfg)

    def test_default_thresholds_and_short_segment_guard_values(self) -> None:
        cfg = DiarizationConfig()
        assert cfg.similarity_threshold == 0.55
        assert cfg.min_new_voice_duration_s == 1.5
        assert cfg.short_segment_similarity_threshold == 0.35
        assert cfg.new_voice_confirmation_count == 2
        assert cfg.instant_new_voice_similarity_threshold == 0.25
        assert cfg.instant_new_voice_duration_s == 3.0
        assert cfg.use_vad_for_embeddings is True

    def test_hf_token_normalization_and_masking(self) -> None:
        assert DiarizationConfig(hf_token="   ").hf_token is None
        assert DiarizationConfig(hf_token=SecretStr("  ")).has_hf_token is False

        secret = "hf_raw_token_abc123"
        cfg = DiarizationConfig(hf_token=f"  {secret}  ")
        assert isinstance(cfg.hf_token, SecretStr)
        assert cfg.get_hf_token() == secret
        assert secret not in repr(cfg)
        assert secret not in str(cfg)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"device": "tpu"},
            {"pipeline_model": "   "},
            {"voice_label_prefix": ""},
            {"unknown_speaker_label": "  "},
            {"similarity_threshold": -0.1},
            {"similarity_threshold": 1.1},
            {"similarity_threshold": float("nan")},
            {"similarity_threshold": float("inf")},
            {"similarity_threshold": True},
            {"min_embedding_duration_s": -0.5},
            {"min_embedding_duration_s": float("nan")},
            {"min_embedding_duration_s": False},
            {"min_new_voice_duration_s": -0.1},
            {"min_new_voice_duration_s": float("nan")},
            {"min_new_voice_duration_s": float("inf")},
            {"min_new_voice_duration_s": True},
            {"short_segment_similarity_threshold": -0.1},
            {"short_segment_similarity_threshold": 1.1},
            {"short_segment_similarity_threshold": float("nan")},
            {"short_segment_similarity_threshold": float("inf")},
            {"short_segment_similarity_threshold": False},
            {"new_voice_confirmation_count": 0},
            {"new_voice_confirmation_count": -1},
            {"new_voice_confirmation_count": True},
            {"instant_new_voice_similarity_threshold": -0.1},
            {"instant_new_voice_similarity_threshold": 1.1},
            {"instant_new_voice_similarity_threshold": float("nan")},
            {"instant_new_voice_duration_s": -0.5},
            {"instant_new_voice_duration_s": float("inf")},
            {"use_vad_for_embeddings": "yes"},
            {"sample_rate": 0},
            {"sample_rate": True},
            {"hf_token": 12345},
        ],
    )
    def test_validation_errors(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            DiarizationConfig(**kwargs)  # type: ignore[arg-type]


class TestDeviceResolutionAndSpeakerTurn:
    def test_device_resolution_validation(self) -> None:
        res = DiarizationDeviceResolution(
            requested_device="cuda",
            active_device="cpu",
            pipeline_model=" pyannote/speaker-diarization-3.1 ",
            embedding_model="   ",
            fell_back_to_cpu=True,
            fallback_reason="no GPU",
        )
        assert res.pipeline_model == "pyannote/speaker-diarization-3.1"
        assert res.embedding_model is None
        assert res.fell_back_to_cpu is True

        with pytest.raises(ValueError):
            DiarizationDeviceResolution(
                requested_device="tpu",  # type: ignore[arg-type]
                active_device="cpu",
                pipeline_model="model",
            )

    def test_speaker_turn_normalizes_embedding_and_computes_duration(self) -> None:
        turn = SpeakerTurn(
            start_s=1.25,
            end_s=3.75,
            local_speaker=" SPEAKER_00 ",
            embedding=np.array([3.0, 4.0], dtype=np.float32),
        )
        assert turn.local_speaker == "SPEAKER_00"
        assert turn.duration_s == pytest.approx(2.5)
        assert turn.embedding is not None
        assert np.allclose(turn.embedding, np.array([0.6, 0.8], dtype=np.float32))

    def test_speaker_turn_rejects_invalid_bounds_and_embeddings(self) -> None:
        with pytest.raises(ValueError):
            SpeakerTurn(start_s=-0.1, end_s=1.0, local_speaker="S0")
        with pytest.raises(ValueError):
            SpeakerTurn(start_s=2.0, end_s=1.0, local_speaker="S0")
        with pytest.raises(ValueError):
            SpeakerTurn(start_s=0.0, end_s=1.0, local_speaker="S0", embedding=np.zeros(4))
        with pytest.raises(ValueError):
            SpeakerTurn(
                start_s=0.0,
                end_s=1.0,
                local_speaker="S0",
                embedding=np.array([1.0, float("nan")]),
            )


class TestVoiceProfileAndMatchResult:
    def test_voice_profile_roundtrip_and_properties(self) -> None:
        profile = VoiceProfile(
            voice_id="Voz 1",
            display_name="Ana",
            centroid=np.array([0.0, 3.0, 4.0], dtype=np.float32),
            sample_count=3,
            total_speech_s=7.5,
        )
        assert profile.speaker_name == "Ana"
        assert profile.is_enrolled is True
        assert np.linalg.norm(profile.centroid) == pytest.approx(1.0)

        payload = profile.to_dict()
        assert payload["voice_id"] == "Voz 1"
        assert payload["speaker_name"] == "Ana"
        assert payload["is_enrolled"] is True

        restored = VoiceProfile.from_dict(payload)
        assert restored.voice_id == profile.voice_id
        assert restored.display_name == profile.display_name
        assert restored.sample_count == 3
        assert restored.total_speech_s == pytest.approx(7.5)
        assert np.allclose(restored.centroid, profile.centroid)

    def test_voice_profile_without_display_name(self) -> None:
        profile = VoiceProfile(
            voice_id="Voz 2",
            display_name="   ",
            centroid=np.array([1.0, 0.0], dtype=np.float32),
        )
        assert profile.display_name is None
        assert profile.speaker_name == "Voz 2"
        assert profile.is_enrolled is False

    def test_voice_match_result_validation(self) -> None:
        match = VoiceMatchResult(
            voice_id="Voz 1",
            speaker_name="Voz 1",
            similarity=0.88,
            is_new_voice=False,
            is_enrolled=False,
            sample_count=2,
        )
        assert match.similarity == pytest.approx(0.88)
        assert match.centroid_updated is True

        short_match = VoiceMatchResult(
            voice_id="Voz 1",
            speaker_name="Voz 1",
            similarity=0.45,
            is_new_voice=False,
            is_enrolled=False,
            sample_count=2,
            centroid_updated=False,
        )
        assert short_match.centroid_updated is False
        assert short_match.decision == "matched"

        pending_match = VoiceMatchResult(
            voice_id="Voz 1",
            speaker_name="Voz 1",
            similarity=0.40,
            is_new_voice=False,
            is_enrolled=False,
            sample_count=2,
            centroid_updated=False,
            decision="pending_candidate",
        )
        assert pending_match.decision == "pending_candidate"

        with pytest.raises(ValueError):
            VoiceMatchResult(
                voice_id="Voz 1",
                speaker_name="Voz 1",
                similarity=1.5,
                is_new_voice=False,
                is_enrolled=False,
                sample_count=1,
            )

    def test_extracted_embedding_normalization_and_validation(self) -> None:
        extracted = ExtractedEmbedding(
            embedding=np.array([3.0, 4.0], dtype=np.float32),
            raw_duration_s=2.5,
            active_duration_s=1.4,
            speech_source="vad",
        )
        assert np.allclose(extracted.embedding, np.array([0.6, 0.8], dtype=np.float32))
        assert extracted.raw_duration_s == pytest.approx(2.5)
        assert extracted.active_duration_s == pytest.approx(1.4)
        assert extracted.speech_source == "vad"

        with pytest.raises(ValueError):
            ExtractedEmbedding(
                embedding=np.zeros(2, dtype=np.float32),
                raw_duration_s=1.0,
                active_duration_s=1.0,
            )
        with pytest.raises(ValueError):
            ExtractedEmbedding(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                raw_duration_s=-0.1,
                active_duration_s=0.5,
            )
        with pytest.raises(ValueError):
            ExtractedEmbedding(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                raw_duration_s=1.0,
                active_duration_s=0.5,
                speech_source="other",  # type: ignore[arg-type]
            )


class TestDiarizedSegmentAndEvents:
    def test_diarized_segment_from_transcribed_segment_and_event_dict(self) -> None:
        transcribed = TranscribedSegment(
            sequence=4,
            t_ini=65.2,
            t_fim=68.7,
            text="Bom dia pessoal",
            audio=np.zeros(1600, dtype=np.float32),
            language="pt",
            avg_logprob=-0.2,
            no_speech_prob=0.05,
            inference_time_s=0.35,
        )
        diarized = DiarizedSegment.from_transcribed_segment(
            transcribed,
            voice_id="Voz 1",
            speaker_name="Carlos",
            similarity=0.91,
            is_new_voice=False,
            is_enrolled=True,
            degraded=False,
        )

        assert diarized.texto == "Bom dia pessoal"
        assert diarized.t_falante == "Carlos"
        assert diarized.duration_s == pytest.approx(3.5)
        assert diarized.mm_ss == "01:05"
        assert diarized.formatted_timestamp == "[01:05]"

        event = diarized.to_event_dict()
        assert event["type"] == "segment"
        assert event["sequence"] == 4
        assert event["speaker_name"] == "Carlos"
        assert event["t_falante"] == "Carlos"
        assert event["text"] == "Bom dia pessoal"
        assert event["texto"] == "Bom dia pessoal"
        assert event["voice_id"] == "Voz 1"
        assert event["is_enrolled"] is True
        assert event["degraded"] is False

    def test_events_serialization(self) -> None:
        detected = VoiceDetectedEvent(
            voice_id="Voz 1",
            speaker_name="Voz 1",
            segment_sequence=0,
            t_ini=12.0,
            t_fim=14.5,
        )
        detected_dict = detected.to_event_dict()
        assert detected_dict["type"] == "voice_detected"
        assert detected_dict["mm_ss"] == "00:12"

        renamed = VoiceRenamedEvent(
            voice_id="Voz 1",
            previous_name="Voz 1",
            new_name="Maria",
            updated_segment_sequences=(0, 2, 5),
        )
        assert renamed.updated_count == 3
        assert renamed.is_merged is False
        renamed_dict = renamed.to_event_dict()
        assert renamed_dict["type"] == "voice_renamed"
        assert renamed_dict["updated_segment_sequences"] == [0, 2, 5]
        assert renamed_dict["updated_count"] == 3
        assert "merged" not in renamed_dict
        assert "merged_from_voice_id" not in renamed_dict
        assert "merged_into_voice_id" not in renamed_dict

        merged = VoiceRenamedEvent(
            voice_id="Voz 1",
            previous_name="Voz 2",
            new_name="Maria",
            updated_segment_sequences=(1, 3),
            merged_from_voice_id="Voz 2",
            merged_into_voice_id="Voz 1",
        )
        assert merged.is_merged is True
        merged_dict = merged.to_event_dict()
        assert merged_dict["merged"] is True
        assert merged_dict["merged_from_voice_id"] == "Voz 2"
        assert merged_dict["merged_into_voice_id"] == "Voz 1"

        with pytest.raises(ValueError):
            VoiceRenamedEvent(
                voice_id="Voz 1",
                previous_name="Voz 2",
                new_name="Maria",
                merged_from_voice_id="Voz 2",
            )

        status = DiarizationStatusEvent(
            status="degraded",
            pipeline_model=DEFAULT_DIARIZATION_MODEL,
            error_code="missing_hf_token",
            message="HF_TOKEN not set",
            hint="Configure HF_TOKEN in .env",
        )
        status_dict = status.to_event_dict()
        assert status_dict["type"] == "diarization_status"
        assert status_dict["status"] == "degraded"
        assert status_dict["error_code"] == "missing_hf_token"
