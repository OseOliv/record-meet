"""Tests for PyannoteDiarizer (loading, CUDA/CPU fallback, embeddings and diarization)."""

from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from diarization.engine import PyannoteDiarizer
from diarization.models import (
    DiarizationConfig,
    DiarizationError,
    DiarizationLoadError,
    EmbeddingExtractionError,
    GatedModelAccessError,
    MissingHFTokenError,
)
from preflight import CudaProbeResult


def _energy_speech_detector(
    audio: np.ndarray,
    *,
    sampling_rate: int = 16000,
) -> list[dict[str, int]]:
    """Deterministic energy-based VAD stand-in for synthetic constant-amplitude test arrays."""
    frame = max(1, int(round(sampling_rate * 0.02)))
    spans: list[dict[str, int]] = []
    start: int | None = None
    for idx in range(0, audio.size, frame):
        chunk = audio[idx : idx + frame]
        active = bool(chunk.size and float(np.sqrt(np.mean(np.square(chunk)))) >= 1e-3)
        if active and start is None:
            start = idx
        elif not active and start is not None:
            spans.append({"start": start, "end": idx})
            start = None
    if start is not None:
        spans.append({"start": start, "end": audio.size})
    return spans


def _ok_cuda_probe() -> CudaProbeResult:
    return CudaProbeResult(
        torch_available=True,
        torch_device_name="NVIDIA GeForce RTX 3060",
        ct2_device_count=1,
        ct2_compute_types=frozenset({"float16", "int8"}),
    )


def _no_cuda_probe() -> CudaProbeResult:
    return CudaProbeResult(
        torch_available=False,
        torch_device_name=None,
        ct2_device_count=0,
        ct2_compute_types=frozenset(),
    )


class _FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.headers: dict[str, str] = {}
        self.request = None


@dataclass
class _FakeSegment:
    start: float
    end: float


class _FakeAnnotation:
    def __init__(self, tracks: list[tuple[float, float, str]]) -> None:
        self._tracks = tracks

    def labels(self) -> list[str]:
        seen: list[str] = []
        for _, _, label in self._tracks:
            if label not in seen:
                seen.append(label)
        return seen

    def itertracks(self, *, yield_label: bool = False) -> list[Any]:
        if yield_label:
            return [
                (_FakeSegment(s, e), f"t{i}", lbl)
                for i, (s, e, lbl) in enumerate(self._tracks)
            ]
        return [(_FakeSegment(s, e), f"t{i}") for i, (s, e, _) in enumerate(self._tracks)]


class _FakeEmbeddingExtractor:
    def __init__(
        self,
        vector: np.ndarray | None = None,
        *,
        min_num_samples: int = 3200,
        dict_only: bool = False,
        fail_with: Exception | None = None,
    ) -> None:
        self.vector = (
            vector if vector is not None else np.array([3.0, 4.0, 0.0], dtype=np.float32)
        )
        self.min_num_samples = min_num_samples
        self.dict_only = dict_only
        self.fail_with = fail_with
        self.calls: list[Any] = []

    def __call__(self, inp: Any) -> np.ndarray:
        self.calls.append(inp)
        if self.fail_with is not None:
            raise self.fail_with
        if self.dict_only:
            if not isinstance(inp, dict):
                raise ValueError("AudioFile mapping expected")
            return self.vector
        assert isinstance(inp, torch.Tensor)
        assert inp.ndim == 3 and inp.shape[0] == 1 and inp.shape[1] == 1
        return self.vector[None, :]


class _FakeInferenceExtractor:
    """Mimics ``pyannote.audio.Inference(model, window='whole')``."""

    def __init__(self, vector: np.ndarray) -> None:
        self.window = "whole"
        self.vector = vector
        self.calls: list[Any] = []

    def __call__(self, inp: Any) -> np.ndarray:
        self.calls.append(inp)
        if not isinstance(inp, dict):
            raise ValueError("Audio.validate_file requires an AudioFile mapping")
        assert isinstance(inp["waveform"], torch.Tensor)
        assert inp["waveform"].ndim == 2 and inp["waveform"].shape[0] == 1
        return self.vector


class _FakePipeline:
    def __init__(
        self,
        *,
        embedding: Any = None,
        fail_cuda_to: bool = False,
        tracks: list[tuple[float, float, str]] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> None:
        self._embedding = embedding
        self.fail_cuda_to = fail_cuda_to
        self.devices: list[torch.device] = []
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self._tracks = tracks or []
        self._embeddings = embeddings

    def to(self, device: torch.device) -> _FakePipeline:
        assert isinstance(device, torch.device)
        self.devices.append(device)
        if self.fail_cuda_to and device.type == "cuda":
            raise RuntimeError("CUDA OOM while moving pipeline")
        return self

    def __call__(self, file_dict: dict[str, Any], **kwargs: Any) -> Any:
        self.calls.append((file_dict, kwargs))
        annotation = _FakeAnnotation(self._tracks)
        if kwargs.get("return_embeddings"):
            return annotation, self._embeddings
        return annotation


class TestPyannoteDiarizerLoad:
    def test_missing_hf_token_raises_clear_error(self) -> None:
        diarizer = PyannoteDiarizer(DiarizationConfig(hf_token=None))
        with pytest.raises(MissingHFTokenError) as exc_info:
            diarizer.load()
        msg = str(exc_info.value)
        assert "HF_TOKEN" in msg
        assert "pyannote/speaker-diarization-3.1" in msg
        assert "pyannote/segmentation-3.0" in msg

    @pytest.mark.parametrize(
        "factory_behavior",
        [
            lambda *_a, **_kw: None,
            lambda *_a, **_kw: (_ for _ in ()).throw(GatedRepoError("gated repo")),
            lambda *_a, **_kw: (_ for _ in ()).throw(RepositoryNotFoundError("not found")),
            lambda *_a, **_kw: (_ for _ in ()).throw(
                HfHubHTTPError("401 unauthorized", response=_FakeResponse(401))
            ),
            lambda *_a, **_kw: (_ for _ in ()).throw(
                HfHubHTTPError("403 forbidden", response=_FakeResponse(403))
            ),
            lambda *_a, **_kw: (_ for _ in ()).throw(
                RuntimeError("Cannot access gated repo pyannote/segmentation-3.0")
            ),
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AttributeError("'NoneType' object has no attribute 'eval'")
            ),
        ],
    )
    def test_gated_model_access_errors_are_clear_and_never_leak_token(
        self,
        factory_behavior: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        secret = "hf_super_secret_token_do_not_leak"
        cfg = DiarizationConfig(device="cpu", hf_token=secret)

        def wrapped_factory(model: str, *, use_auth_token: str, cache_dir: Any = None) -> Any:
            assert use_auth_token == secret
            return factory_behavior(model, use_auth_token=use_auth_token, cache_dir=cache_dir)

        diarizer = PyannoteDiarizer(cfg, pipeline_factory=wrapped_factory)
        with caplog.at_level(logging.DEBUG), pytest.raises(GatedModelAccessError) as exc_info:
            diarizer.load()

        msg = str(exc_info.value)
        assert "https://huggingface.co/pyannote/speaker-diarization-3.1" in msg
        assert "https://huggingface.co/pyannote/segmentation-3.0" in msg
        assert secret not in msg
        assert secret not in caplog.text

    def test_token_is_sanitized_even_if_underlying_exception_echoes_it(self) -> None:
        secret = "hf_echoed_secret_value"
        cfg = DiarizationConfig(device="cpu", hf_token=secret)

        def leaking_factory(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError(f"Network error while sending token {secret}")

        diarizer = PyannoteDiarizer(cfg, pipeline_factory=leaking_factory)
        with pytest.raises(DiarizationLoadError) as exc_info:
            diarizer.load()
        formatted_tb = "".join(traceback.format_exception(exc_info.value))
        assert secret not in str(exc_info.value)
        assert secret not in formatted_tb
        assert exc_info.value.__cause__ is None
        assert "***" in str(exc_info.value)

    def test_token_never_leaks_in_formatted_traceback_across_engine_paths(self) -> None:
        secret = "hf_deep_secret_token_987654"

        class _LeakingMovePipeline(_FakePipeline):
            def to(self, device: torch.device) -> _FakePipeline:
                raise RuntimeError(f"move failed with {secret}")

        # 1. _move_pipeline_to_device
        diarizer_move = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token=secret),
            pipeline_factory=lambda *_a, **_kw: _LeakingMovePipeline(
                embedding=_FakeEmbeddingExtractor()
            ),
        )
        with pytest.raises(DiarizationLoadError) as move_exc:
            diarizer_move.load()
        assert secret not in "".join(traceback.format_exception(move_exc.value))

        # 2. _resolve_embedding_extractor
        def leaking_emb_factory(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError(f"embedding download failed with {secret}")

        diarizer_emb_load = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token=secret, embedding_model="custom/emb"),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(),
            embedding_factory=leaking_emb_factory,
        )
        with pytest.raises(DiarizationLoadError) as emb_load_exc:
            diarizer_emb_load.load()
        assert secret not in "".join(traceback.format_exception(emb_load_exc.value))

        # 3. extract_embedding
        failing_extractor = _FakeEmbeddingExtractor(
            fail_with=RuntimeError(f"inference failed with {secret}")
        )
        diarizer_extract = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token=secret),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=failing_extractor),
            speech_detector=_energy_speech_detector,
        )
        with pytest.raises(EmbeddingExtractionError) as extract_exc:
            diarizer_extract.extract_embedding(np.ones(16000, dtype=np.float32))
        assert secret not in "".join(traceback.format_exception(extract_exc.value))

        # 4. diarize_audio
        class _LeakingCallPipeline(_FakePipeline):
            def __call__(self, file_dict: dict[str, Any], **kwargs: Any) -> Any:
                raise RuntimeError(f"diarize failed with {secret}")

        diarizer_run = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token=secret),
            pipeline_factory=lambda *_a, **_kw: _LeakingCallPipeline(
                embedding=_FakeEmbeddingExtractor()
            ),
        )
        with pytest.raises(DiarizationError) as run_exc:
            diarizer_run.diarize_audio(np.ones(16000, dtype=np.float32))
        assert secret not in "".join(traceback.format_exception(run_exc.value))

    def test_cpu_mode_skips_cuda_bootstrap_and_probe_and_reuses_internal_embedding(self) -> None:
        bootstrap_called = False
        probe_called = False
        embedding = _FakeEmbeddingExtractor()
        pipeline = _FakePipeline(embedding=embedding)

        def fail_bootstrap() -> None:
            nonlocal bootstrap_called
            bootstrap_called = True
            raise AssertionError("CUDA bootstrap must not run in CPU mode")

        def fail_probe() -> CudaProbeResult:
            nonlocal probe_called
            probe_called = True
            raise AssertionError("CUDA probe must not run in CPU mode")

        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: pipeline,
            cuda_bootstrapper=fail_bootstrap,
            cuda_probe=fail_probe,
        )
        res = diarizer.load()

        assert bootstrap_called is False
        assert probe_called is False
        assert res.requested_device == "cpu"
        assert res.active_device == "cpu"
        assert res.fell_back_to_cpu is False
        assert pipeline.devices == [torch.device("cpu")]
        assert diarizer.is_loaded is True

    def test_cuda_load_success_and_idempotency(self) -> None:
        pipeline = _FakePipeline(embedding=_FakeEmbeddingExtractor())
        calls = 0

        def factory(model: str, *, use_auth_token: str, cache_dir: Any = None) -> Any:
            nonlocal calls
            calls += 1
            return pipeline

        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cuda", hf_token="hf_valid"),
            pipeline_factory=factory,
            cuda_bootstrapper=lambda: None,
            cuda_probe=_ok_cuda_probe,
        )
        first = diarizer.load()
        second = diarizer.load()

        assert calls == 1
        assert first == second
        assert first.active_device == "cuda"
        assert first.fell_back_to_cpu is False
        assert pipeline.devices == [torch.device("cuda")]

    def test_cuda_unavailable_falls_back_to_cpu_when_enabled(self) -> None:
        pipeline = _FakePipeline(embedding=_FakeEmbeddingExtractor())
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cuda", auto_fallback_to_cpu=True, hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: pipeline,
            cuda_bootstrapper=lambda: None,
            cuda_probe=_no_cuda_probe,
        )
        res = diarizer.load()

        assert res.requested_device == "cuda"
        assert res.active_device == "cpu"
        assert res.fell_back_to_cpu is True
        assert res.fallback_reason is not None
        assert pipeline.devices == [torch.device("cpu")]

    def test_cuda_unavailable_raises_when_fallback_disabled(self) -> None:
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cuda", auto_fallback_to_cpu=False, hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=_FakeEmbeddingExtractor()),
            cuda_bootstrapper=lambda: None,
            cuda_probe=_no_cuda_probe,
        )
        with pytest.raises(DiarizationLoadError, match="--device cpu"):
            diarizer.load()

    def test_pipeline_to_cuda_failure_falls_back_to_cpu(self) -> None:
        pipeline = _FakePipeline(embedding=_FakeEmbeddingExtractor(), fail_cuda_to=True)
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cuda", auto_fallback_to_cpu=True, hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: pipeline,
            cuda_bootstrapper=lambda: None,
            cuda_probe=_ok_cuda_probe,
        )
        res = diarizer.load()
        assert res.active_device == "cpu"
        assert res.fell_back_to_cpu is True
        assert pipeline.devices == [torch.device("cuda"), torch.device("cpu")]

    def test_missing_internal_embedding_raises_load_error(self) -> None:
        pipeline = _FakePipeline(embedding=None)
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: pipeline,
        )
        with pytest.raises(DiarizationLoadError, match="_embedding"):
            diarizer.load()

    def test_explicit_embedding_model_uses_embedding_factory(self) -> None:
        pipeline = _FakePipeline(embedding=None)
        custom_extractor = _FakeEmbeddingExtractor()
        captured: dict[str, Any] = {}

        def emb_factory(model_name: str, *, use_auth_token: str, device: torch.device) -> Any:
            captured["model_name"] = model_name
            captured["use_auth_token"] = use_auth_token
            captured["device"] = device
            return custom_extractor

        diarizer = PyannoteDiarizer(
            DiarizationConfig(
                device="cpu",
                hf_token="hf_valid",
                embedding_model="pyannote/wespeaker-voxceleb-resnet34-LM",
            ),
            pipeline_factory=lambda *_a, **_kw: pipeline,
            embedding_factory=emb_factory,
        )
        res = diarizer.load()
        assert res.embedding_model == "pyannote/wespeaker-voxceleb-resnet34-LM"
        assert captured["device"] == torch.device("cpu")


class TestPyannoteDiarizerInference:
    def test_extract_embedding_handles_short_empty_valid_and_dict_fallback(self) -> None:
        extractor = _FakeEmbeddingExtractor(
            vector=np.array([3.0, 4.0], dtype=np.float32),
            min_num_samples=8000,
        )
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid", min_embedding_duration_s=0.4),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=extractor),
            speech_detector=_energy_speech_detector,
        )

        assert diarizer.extract_embedding(np.array([], dtype=np.float32)) is None
        # Shorter than min_embedding_duration_s (0.2s < 0.4s)
        assert diarizer.extract_embedding(np.ones(3200, dtype=np.float32)) is None
        # Longer than 0.4s (6400 samples) but shorter than extractor.min_num_samples (8000)
        assert diarizer.extract_embedding(np.ones(6400, dtype=np.float32)) is None

        emb = diarizer.extract_embedding(np.ones(16000, dtype=np.float32))
        assert emb is not None
        assert emb.dtype == np.float32
        assert np.allclose(emb, np.array([0.6, 0.8], dtype=np.float32))

        # Dict-only fallback triggered by ValueError (matching pyannote Audio.validate_file)
        dict_extractor = _FakeEmbeddingExtractor(
            vector=np.array([0.0, 5.0], dtype=np.float32),
            dict_only=True,
        )
        diarizer_dict = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=dict_extractor),
            speech_detector=_energy_speech_detector,
        )
        emb_dict = diarizer_dict.extract_embedding(np.ones(16000, dtype=np.float32))
        assert emb_dict is not None
        assert np.allclose(emb_dict, np.array([0.0, 1.0], dtype=np.float32))
        assert len(dict_extractor.calls) == 2

        # Inference-style extractor with window="whole" receives AudioFile dict directly
        inference_extractor = _FakeInferenceExtractor(np.array([3.0, 4.0], dtype=np.float32))
        diarizer_inf = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=inference_extractor),
            speech_detector=_energy_speech_detector,
        )
        emb_inf = diarizer_inf.extract_embedding(np.ones(16000, dtype=np.float32))
        assert emb_inf is not None
        assert np.allclose(emb_inf, np.array([0.6, 0.8], dtype=np.float32))
        assert len(inference_extractor.calls) == 1
        assert isinstance(inference_extractor.calls[0], dict)

    def test_extract_embedding_trims_edge_silence_rejects_silence_and_logs_debug(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        extractor = _FakeEmbeddingExtractor(
            vector=np.array([3.0, 4.0], dtype=np.float32),
            min_num_samples=400,
        )
        secret = "hf_debug_log_secret_token"
        diarizer = PyannoteDiarizer(
            DiarizationConfig(
                device="cpu",
                hf_token=secret,
                min_embedding_duration_s=0.4,
                use_vad_for_embeddings=False,
            ),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=extractor),
        )

        # Pure silence is skipped without invoking the extractor
        with caplog.at_level(logging.DEBUG, logger="diarization.engine"):
            assert diarizer.extract_embedding(np.zeros(32000, dtype=np.float32)) is None
        assert len(extractor.calls) == 0
        assert "reason=silence_only" in caplog.text
        assert secret not in caplog.text

        # Long segment (2.0s) with only 0.2s of active speech is skipped after trim
        caplog.clear()
        short_active = np.concatenate(
            [
                np.zeros(14400, dtype=np.float32),
                np.full(3200, 0.2, dtype=np.float32),
                np.zeros(14400, dtype=np.float32),
            ]
        )
        with caplog.at_level(logging.DEBUG, logger="diarization.engine"):
            assert diarizer.extract_embedding(short_active) is None
        assert len(extractor.calls) == 0
        assert "reason=active_below_min_duration" in caplog.text

        # Segment with 0.5s leading and 0.5s trailing silence around 1.0s speech is trimmed
        caplog.clear()
        padded_speech = np.concatenate(
            [
                np.zeros(8000, dtype=np.float32),
                np.full(16000, 0.25, dtype=np.float32),
                np.zeros(8000, dtype=np.float32),
            ]
        )
        with caplog.at_level(logging.DEBUG, logger="diarization.engine"):
            emb = diarizer.extract_embedding(padded_speech)
        assert emb is not None
        assert len(extractor.calls) == 1
        trimmed_tensor = extractor.calls[0]
        assert isinstance(trimmed_tensor, torch.Tensor)
        # 16000 active samples + 1 pad frame (320 samples) on each side = 16640 samples
        assert trimmed_tensor.shape == (1, 1, 16640)
        assert "raw_duration_s=2.000" in caplog.text
        assert "active_duration_s=1.040" in caplog.text
        assert "embedding_dim=2" in caplog.text
        assert "speech_source=rms" in caplog.text
        assert secret not in caplog.text

    def test_extract_embedding_result_uses_vad_removes_internal_pauses_and_falls_back_to_rms(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        extractor = _FakeEmbeddingExtractor(
            vector=np.array([3.0, 4.0], dtype=np.float32),
            min_num_samples=400,
        )
        # 0.5s speech + 0.5s silence + 0.5s speech = 1.5s raw, 1.0s active
        audio_with_pause = np.concatenate(
            [
                np.full(8000, 0.25, dtype=np.float32),
                np.zeros(8000, dtype=np.float32),
                np.full(8000, 0.25, dtype=np.float32),
            ]
        )

        # 1. VAD path removes internal pauses and reports active_duration_s
        diarizer_vad = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid", use_vad_for_embeddings=True),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=extractor),
            speech_detector=lambda _audio, *, sampling_rate=16000: [
                {"start": 16000, "end": 24000},
                {"start": 0, "end": 8000},
            ],
        )
        result = diarizer_vad.extract_embedding_result(audio_with_pause)
        assert result is not None
        assert result.speech_source == "vad"
        assert result.raw_duration_s == pytest.approx(1.5)
        assert result.active_duration_s == pytest.approx(1.0)
        assert extractor.calls[-1].shape == (1, 1, 16000)

        # 2. VAD returning [] rejects non-speech noise without invoking extractor
        extractor.calls.clear()
        diarizer_no_speech = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid", use_vad_for_embeddings=True),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=extractor),
            speech_detector=lambda _audio, *, sampling_rate=16000: [],
        )
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="diarization.engine"):
            assert diarizer_no_speech.extract_embedding_result(audio_with_pause) is None
        assert len(extractor.calls) == 0
        assert "reason=vad_no_speech" in caplog.text

        # 3. VAD raising exception falls back safely to RMS (which also removes >=200ms pauses)
        def broken_vad(_audio: np.ndarray, *, sampling_rate: int = 16000) -> list[dict[str, int]]:
            raise RuntimeError("onnx vad unavailable")

        diarizer_fallback = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid", use_vad_for_embeddings=True),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=extractor),
            speech_detector=broken_vad,
        )
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="diarization.engine"):
            fallback_res = diarizer_fallback.extract_embedding_result(audio_with_pause)
        assert fallback_res is not None
        assert fallback_res.speech_source == "rms"
        assert fallback_res.raw_duration_s == pytest.approx(1.5)
        # Two 8000-sample bursts + 1 pad frame (320 samples) on each side of the gap = 16640 samples
        assert fallback_res.active_duration_s == pytest.approx(16640 / 16000)
        assert "falling back to RMS" in caplog.text

    def test_extract_embedding_validation_and_error_wrapping(self) -> None:
        bad_extractor = _FakeEmbeddingExtractor(vector=np.array([1.0, float("nan")]))
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: _FakePipeline(embedding=bad_extractor),
            speech_detector=_energy_speech_detector,
        )
        with pytest.raises(ValueError, match="16000 Hz"):
            diarizer.extract_embedding(np.ones(16000, dtype=np.float32), sample_rate=8000)
        with pytest.raises(ValueError, match="1D"):
            diarizer.extract_embedding(np.ones((1, 16000), dtype=np.float32))
        with pytest.raises(EmbeddingExtractionError):
            diarizer.extract_embedding(np.ones(16000, dtype=np.float32))

    def test_diarize_audio_maps_tracks_and_embeddings_sorted(self) -> None:
        tracks = [
            (2.5, 4.0, "SPEAKER_01"),
            (0.0, 2.0, "SPEAKER_00"),
        ]
        embeddings = np.array(
            [
                [0.0, 3.0, 4.0],  # SPEAKER_01 (first seen in labels())
                [1.0, 0.0, 0.0],  # SPEAKER_00
            ],
            dtype=np.float32,
        )
        pipeline = _FakePipeline(
            embedding=_FakeEmbeddingExtractor(),
            tracks=tracks,
            embeddings=embeddings,
        )
        diarizer = PyannoteDiarizer(
            DiarizationConfig(device="cpu", hf_token="hf_valid"),
            pipeline_factory=lambda *_a, **_kw: pipeline,
        )

        assert diarizer.diarize_audio(np.array([], dtype=np.float32)) == []

        turns = diarizer.diarize_audio(
            np.ones(16000 * 4, dtype=np.float32),
            min_speakers=1,
            max_speakers=3,
        )
        assert len(turns) == 2
        assert turns[0].local_speaker == "SPEAKER_00"
        assert turns[0].start_s == 0.0 and turns[0].end_s == 2.0
        assert turns[0].embedding is not None
        assert np.allclose(turns[0].embedding, np.array([1.0, 0.0, 0.0], dtype=np.float32))

        assert turns[1].local_speaker == "SPEAKER_01"
        assert turns[1].start_s == 2.5 and turns[1].end_s == 4.0
        assert turns[1].embedding is not None
        assert np.allclose(turns[1].embedding, np.array([0.0, 0.6, 0.8], dtype=np.float32))

        file_dict, kwargs = pipeline.calls[0]
        assert file_dict["waveform"].shape == (1, 16000 * 4)
        assert file_dict["sample_rate"] == 16000
        assert kwargs == {"return_embeddings": True, "min_speakers": 1, "max_speakers": 3}

        with pytest.raises(ValueError, match="min_speakers"):
            diarizer.diarize_audio(
                np.ones(16000, dtype=np.float32),
                min_speakers=4,
                max_speakers=2,
            )
