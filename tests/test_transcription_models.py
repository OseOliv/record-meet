"""Unit tests for transcription models, configs, timestamp formatting and exceptions."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from config import Settings
from transcription.models import (
    AudioWindow,
    DeviceResolution,
    ModelLoadError,
    TranscribedSegment,
    TranscriptionConfig,
    TranscriptionError,
    VadConfig,
    format_timestamp_mmss,
)


class TestFormatTimestampMmss:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0.0, "00:00"),
            (5.9, "00:05"),
            (65.4, "01:05"),
            (600.0, "10:00"),
            (3661.0, "61:01"),
        ],
    )
    def test_valid_values(self, seconds: float, expected: str) -> None:
        assert format_timestamp_mmss(seconds) == expected

    @pytest.mark.parametrize("bad", [-0.01, -10.0, math.nan, math.inf, -math.inf, True])
    def test_rejects_invalid_values(self, bad: object) -> None:
        with pytest.raises(ValueError):
            format_timestamp_mmss(bad)  # type: ignore[arg-type]


class TestVadConfig:
    def test_defaults_and_to_vad_options(self) -> None:
        cfg = VadConfig()
        assert cfg.threshold == 0.5
        assert cfg.neg_threshold is None
        assert cfg.min_speech_duration_ms == 250
        assert math.isinf(cfg.max_speech_duration_s)
        assert cfg.min_silence_duration_ms == 500
        assert cfg.speech_pad_ms == 250

        opts = cfg.to_vad_options()
        assert opts.threshold == 0.5
        assert opts.neg_threshold is None
        assert opts.min_speech_duration_ms == 250
        assert opts.min_silence_duration_ms == 500
        assert opts.speech_pad_ms == 250

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            VadConfig(threshold=1.5)
        with pytest.raises(ValueError, match="threshold"):
            VadConfig(threshold=math.nan)
        with pytest.raises(ValueError, match="neg_threshold"):
            VadConfig(threshold=0.4, neg_threshold=0.5)
        with pytest.raises(ValueError, match="min_speech_duration_ms"):
            VadConfig(min_speech_duration_ms=-1)
        with pytest.raises(ValueError, match="max_speech_duration_s"):
            VadConfig(max_speech_duration_s=0.0)
        with pytest.raises(ValueError, match="min_silence_duration_ms"):
            VadConfig(min_silence_duration_ms=-10)
        with pytest.raises(ValueError, match="speech_pad_ms"):
            VadConfig(speech_pad_ms=-5)


class TestTranscriptionConfig:
    def test_defaults_and_from_settings(self) -> None:
        cuda_settings = Settings(_env_file=None, device="cuda")
        cfg_cuda = TranscriptionConfig.from_settings(cuda_settings)
        assert cfg_cuda.device == "cuda"
        assert cfg_cuda.model_name == "large-v3"
        assert cfg_cuda.compute_type == "float16"
        assert cfg_cuda.language == "pt"

        cpu_settings = Settings(_env_file=None, device="cpu", whisper_language="en")
        cfg_cpu = TranscriptionConfig.from_settings(
            cpu_settings,
            beam_size=3,
            download_root="/tmp/opencode/models",
        )
        assert cfg_cpu.device == "cpu"
        assert cfg_cpu.model_name == "small"
        assert cfg_cpu.compute_type == "int8"
        assert cfg_cpu.language == "en"
        assert cfg_cpu.beam_size == 3
        assert cfg_cpu.download_root == Path("/tmp/opencode/models")

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="device"):
            TranscriptionConfig(device="tpu")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="model_name"):
            TranscriptionConfig(model_name="   ")
        with pytest.raises(ValueError, match="language"):
            TranscriptionConfig(language="  ")
        with pytest.raises(ValueError, match="min_window_s"):
            TranscriptionConfig(min_window_s=0.0)
        with pytest.raises(ValueError, match="max_window_s"):
            TranscriptionConfig(min_window_s=3.0, max_window_s=2.0)
        with pytest.raises(ValueError, match="overlap_s"):
            TranscriptionConfig(min_window_s=2.0, overlap_s=2.0)
        with pytest.raises(ValueError, match="overlap_s"):
            TranscriptionConfig(min_window_s=2.0, overlap_s=-0.1)
        with pytest.raises(ValueError, match="beam_size"):
            TranscriptionConfig(beam_size=0)
        with pytest.raises(ValueError, match="no_speech_threshold"):
            TranscriptionConfig(no_speech_threshold=1.2)
        with pytest.raises(ValueError, match="cpu_threads"):
            TranscriptionConfig(cpu_threads=-1)
        with pytest.raises(ValueError, match="speech_pad_ms"):
            TranscriptionConfig(min_window_s=1.0, vad=VadConfig(speech_pad_ms=1000))

    def test_exception_hierarchy(self) -> None:
        assert issubclass(TranscriptionError, RuntimeError)
        assert issubclass(ModelLoadError, TranscriptionError)


class TestAudioWindowAndTranscribedSegment:
    def test_audio_window_validation_and_duration(self) -> None:
        win = AudioWindow(
            audio=np.zeros(16000, dtype=np.float32),
            sample_rate=16000,
            start_s=2.0,
            end_s=3.0,
            overlap_prefix_s=0.5,
        )
        assert win.duration_s == pytest.approx(1.0)
        assert win.audio.dtype == np.float32

        with pytest.raises(ValueError, match="1D"):
            AudioWindow(
                audio=np.zeros((10, 2), dtype=np.float32),
                sample_rate=16000,
                start_s=0.0,
                end_s=1.0,
            )
        with pytest.raises(ValueError, match="end_s"):
            AudioWindow(
                audio=np.zeros(1600, dtype=np.float32),
                sample_rate=16000,
                start_s=2.0,
                end_s=1.0,
            )
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_audio = np.array([0.0, bad_val, 0.1], dtype=np.float32)
            with pytest.raises(ValueError, match="finite"):
                AudioWindow(audio=bad_audio, sample_rate=16000, start_s=0.0, end_s=1.0)

    def test_transcribed_segment_properties_and_event_dict(self) -> None:
        audio = np.ones(16000, dtype=np.float32) * 0.25
        seg = TranscribedSegment(
            sequence=3,
            t_ini=65.4,
            t_fim=67.4,
            text="Olá pessoal",
            audio=audio,
            sample_rate=16000,
            language="pt",
            avg_logprob=-0.2,
            no_speech_prob=0.05,
            inference_time_s=0.2,
        )
        assert seg.texto == "Olá pessoal"
        assert seg.duration_s == pytest.approx(2.0)
        assert seg.mm_ss == "01:05"
        assert seg.formatted_timestamp == "[01:05]"
        assert seg.rtf == pytest.approx(0.1)

        event = seg.to_event_dict()
        assert "audio" not in event
        assert event["sequence"] == 3
        assert event["text"] == "Olá pessoal"
        assert event["texto"] == "Olá pessoal"
        assert event["mm_ss"] == "01:05"
        assert event["formatted_timestamp"] == "[01:05]"
        assert event["rtf"] == pytest.approx(0.1)

        event_with_audio = seg.to_event_dict(include_audio=True)
        assert np.array_equal(event_with_audio["audio"], audio)

    def test_segment_zero_duration_rtf_is_none(self) -> None:
        seg = TranscribedSegment(
            sequence=0,
            t_ini=1.0,
            t_fim=1.0,
            text="Oi",
            audio=np.empty((0,), dtype=np.float32),
            inference_time_s=0.1,
        )
        assert seg.rtf is None

    def test_device_resolution_dataclass(self) -> None:
        res = DeviceResolution(
            requested_device="cuda",
            active_device="cpu",
            model_name="small",
            compute_type="int8",
            fell_back_to_cpu=True,
            fallback_reason="no GPU",
        )
        assert res.fell_back_to_cpu is True
        assert res.fallback_reason == "no GPU"
