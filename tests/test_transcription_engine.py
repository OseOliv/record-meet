"""Unit tests for WhisperTranscriber (GPU loading, CPU fallback and window transcription)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from preflight import CudaProbeResult
from transcription.engine import WhisperTranscriber
from transcription.models import (
    AudioWindow,
    ModelLoadError,
    TranscriptionConfig,
    TranscriptionError,
)


@dataclass
class _FakeRawSegment:
    start: float
    end: float
    text: str
    avg_logprob: float = -0.15
    no_speech_prob: float = 0.02


@dataclass
class _FakeInfo:
    language: str = "pt"


class _FakeWhisperModel:
    def __init__(self, segments: list[_FakeRawSegment], language: str = "pt") -> None:
        self._segments = segments
        self._language = language
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, _FakeInfo]:
        self.calls.append({"audio": audio, **kwargs})
        return iter(self._segments), _FakeInfo(language=self._language)


def _cuda_ready_probe() -> CudaProbeResult:
    return CudaProbeResult(
        torch_available=True,
        torch_device_name="NVIDIA GeForce RTX 3060",
        ct2_device_count=1,
        ct2_compute_types=frozenset({"float16", "int8", "float32"}),
    )


def _cuda_missing_probe() -> CudaProbeResult:
    return CudaProbeResult(
        torch_available=False,
        torch_device_name=None,
        ct2_device_count=0,
        ct2_compute_types=frozenset(),
    )


class TestWhisperTranscriberLoad:
    def test_cuda_load_success(self) -> None:
        bootstrapped = []
        created: list[dict[str, Any]] = []
        fake_model = _FakeWhisperModel([])

        def factory(model_name: str, **kwargs: Any) -> Any:
            created.append({"model_name": model_name, **kwargs})
            return fake_model

        engine = WhisperTranscriber(
            TranscriptionConfig(device="cuda", model_name="large-v3", compute_type="float16"),
            model_factory=factory,
            cuda_bootstrapper=lambda: bootstrapped.append(True),
            cuda_probe=_cuda_ready_probe,
        )
        res = engine.load()
        assert len(bootstrapped) == 1
        assert res.requested_device == "cuda"
        assert res.active_device == "cuda"
        assert res.model_name == "large-v3"
        assert res.compute_type == "float16"
        assert res.fell_back_to_cpu is False
        assert engine.is_loaded is True
        assert engine.model_load_time_s is not None
        assert created[0]["device"] == "cuda"

        # Idempotent reload does not instantiate a second model
        assert engine.load() == res
        assert len(created) == 1

    def test_cuda_unavailable_falls_back_to_cpu_when_enabled(self) -> None:
        created: list[dict[str, Any]] = []

        def factory(model_name: str, **kwargs: Any) -> Any:
            created.append({"model_name": model_name, **kwargs})
            return _FakeWhisperModel([])

        engine = WhisperTranscriber(
            TranscriptionConfig(
                device="cuda",
                model_name="large-v3",
                compute_type="float16",
                cpu_fallback_model="small",
                cpu_fallback_compute_type="int8",
                auto_fallback_to_cpu=True,
            ),
            model_factory=factory,
            cuda_bootstrapper=lambda: None,
            cuda_probe=_cuda_missing_probe,
        )
        res = engine.load()
        assert res.requested_device == "cuda"
        assert res.active_device == "cpu"
        assert res.model_name == "small"
        assert res.compute_type == "int8"
        assert res.fell_back_to_cpu is True
        assert res.fallback_reason is not None
        assert len(created) == 1
        assert created[0]["device"] == "cpu"
        assert created[0]["model_name"] == "small"

    def test_cuda_model_init_exception_falls_back_to_cpu(self) -> None:
        calls: list[str] = []

        def factory(model_name: str, *, device: str, **kwargs: Any) -> Any:
            calls.append(f"{device}:{model_name}")
            if device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return _FakeWhisperModel([])

        engine = WhisperTranscriber(
            TranscriptionConfig(device="cuda", auto_fallback_to_cpu=True),
            model_factory=factory,
            cuda_bootstrapper=lambda: None,
            cuda_probe=_cuda_ready_probe,
        )
        res = engine.load()
        assert calls == ["cuda:large-v3", "cpu:small"]
        assert res.active_device == "cpu"
        assert res.fell_back_to_cpu is True
        assert "CUDA out of memory" in (res.fallback_reason or "")

    def test_cuda_unavailable_raises_when_fallback_disabled(self) -> None:
        engine = WhisperTranscriber(
            TranscriptionConfig(device="cuda", auto_fallback_to_cpu=False),
            model_factory=lambda *a, **kw: _FakeWhisperModel([]),
            cuda_bootstrapper=lambda: None,
            cuda_probe=_cuda_missing_probe,
        )
        with pytest.raises(ModelLoadError, match="--device cpu"):
            engine.load()

    def test_cpu_mode_skips_cuda_bootstrap_and_probe(self) -> None:
        def fail_if_called() -> Any:
            raise AssertionError("CUDA bootstrap/probe must not run in CPU mode")

        created: list[dict[str, Any]] = []
        engine = WhisperTranscriber(
            TranscriptionConfig(device="cpu", model_name="medium", compute_type="int8"),
            model_factory=lambda model_name, **kw: (
                created.append({"model_name": model_name, **kw}) or _FakeWhisperModel([])
            ),
            cuda_bootstrapper=fail_if_called,
            cuda_probe=fail_if_called,
        )
        res = engine.load()
        assert res.requested_device == "cpu"
        assert res.active_device == "cpu"
        assert res.model_name == "medium"
        assert res.compute_type == "int8"
        assert res.fell_back_to_cpu is False


class TestWhisperTranscriberTranscribe:
    def test_transcribe_window_maps_timestamps_and_copies_audio_slices(self) -> None:
        fake_model = _FakeWhisperModel(
            [
                _FakeRawSegment(start=0.0, end=1.0, text="  Bom dia  "),
                _FakeRawSegment(start=1.0, end=1.5, text="   "),
                _FakeRawSegment(start=1.5, end=2.5, text="vamos começar"),
            ],
            language="pt",
        )
        engine = WhisperTranscriber(
            TranscriptionConfig(device="cpu", model_name="small", compute_type="int8"),
            model_factory=lambda *a, **kw: fake_model,
        )

        raw_audio = np.linspace(-0.5, 0.5, 48000, dtype=np.float32)  # 3.0 s @ 16 kHz
        window = AudioWindow(audio=raw_audio, sample_rate=16000, start_s=10.0, end_s=13.0)

        segments = engine.transcribe_window(window, starting_sequence=5)
        assert len(segments) == 2

        assert segments[0].sequence == 5
        assert segments[0].text == "Bom dia"
        assert segments[0].t_ini == pytest.approx(10.0)
        assert segments[0].t_fim == pytest.approx(11.0)
        assert segments[0].audio.size == 16000
        assert segments[0].audio.dtype == np.float32

        # Verify slice is an independent copy
        segments[0].audio[0] = 0.999
        assert raw_audio[0] != 0.999

        assert segments[1].sequence == 6
        assert segments[1].text == "vamos começar"
        assert segments[1].t_ini == pytest.approx(11.5)
        assert segments[1].t_fim == pytest.approx(12.5)
        assert segments[1].audio.size == 16000

        call = fake_model.calls[0]
        assert call["language"] == "pt"
        assert call["vad_filter"] is True
        assert call["vad_parameters"] is not None

    def test_transcribe_window_wraps_errors(self) -> None:
        class _BrokenModel:
            def transcribe(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("boom")

        engine = WhisperTranscriber(
            TranscriptionConfig(device="cpu", model_name="small", compute_type="int8"),
            model_factory=lambda *a, **kw: _BrokenModel(),
        )
        window = AudioWindow(
            audio=np.zeros(16000, dtype=np.float32),
            sample_rate=16000,
            start_s=0.0,
            end_s=1.0,
        )
        with pytest.raises(TranscriptionError, match="boom"):
            engine.transcribe_window(window)

    def test_transcribe_window_rejects_non_16k_sample_rate(self) -> None:
        engine = WhisperTranscriber(
            TranscriptionConfig(device="cpu", model_name="small", compute_type="int8"),
            model_factory=lambda *a, **kw: _FakeWhisperModel([]),
        )
        window = AudioWindow(
            audio=np.zeros(8000, dtype=np.float32),
            sample_rate=8000,
            start_s=0.0,
            end_s=1.0,
        )
        with pytest.raises(ValueError, match="16000"):
            engine.transcribe_window(window)
