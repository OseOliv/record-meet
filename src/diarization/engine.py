"""pyannote.audio diarization and speaker embedding engine with CUDA fallback."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from audio.processing import TARGET_SAMPLE_RATE
from config import DeviceType
from diarization.models import (
    DiarizationConfig,
    DiarizationDeviceResolution,
    DiarizationError,
    DiarizationLoadError,
    EmbeddingExtractionError,
    ExtractedEmbedding,
    GatedModelAccessError,
    MissingHFTokenError,
    SpeakerTurn,
)
from diarization.voices import normalize_embedding
from preflight import CudaProbeResult, probe_cuda_runtime
from runtime import bootstrap_cuda_libraries

logger = logging.getLogger(__name__)

PipelineFactory = Callable[..., Any]
EmbeddingFactory = Callable[..., Any]
SpeechDetector = Callable[..., list[dict[str, int]]]

GATED_MODEL_URLS: tuple[str, ...] = (
    "https://huggingface.co/pyannote/speaker-diarization-3.1",
    "https://huggingface.co/pyannote/segmentation-3.0",
)


def _sanitize_error_text(text: str, token: str | None) -> str:
    if token and token in text:
        return text.replace(token, "***")
    return text


def _exception_chain_contains_token(exc: BaseException, token: str) -> bool:
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if token in str(current) or token in repr(current):
            return True
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return False


def _safe_cause(exc: BaseException, token: str | None) -> BaseException | None:
    """Return ``exc`` for exception chaining, or ``None`` if its chain exposes ``token``."""
    if token and _exception_chain_contains_token(exc, token):
        return None
    return exc


def _is_inference_extractor(extractor: Any) -> bool:
    """Return True when ``extractor`` follows pyannote ``Inference`` AudioFile semantics."""
    if hasattr(extractor, "window"):
        return True
    try:
        from pyannote.audio import Inference
    except Exception:  # pragma: no cover - defensive import guard
        return False
    return isinstance(extractor, Inference)


def _gated_access_message(model_name: str, detail: str | None = None) -> str:
    urls = " and ".join(GATED_MODEL_URLS)
    base = (
        f"Hugging Face denied access to gated pyannote model '{model_name}'. "
        f"Accept the user conditions at {urls} and verify HF_TOKEN in .env."
    )
    if detail:
        return f"{base} Details: {detail}"
    return base


def _is_gated_access_exception(exc: BaseException) -> bool:
    """Return True when an exception indicates HF authentication or gated model refusal."""
    try:
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except Exception:  # pragma: no cover - defensive import guard
        GatedRepoError = ()  # type: ignore[assignment,misc]
        RepositoryNotFoundError = ()  # type: ignore[assignment,misc]
        HfHubHTTPError = ()  # type: ignore[assignment,misc]

    if isinstance(exc, (GatedRepoError, RepositoryNotFoundError)):
        return True

    if isinstance(exc, HfHubHTTPError):
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code in (401, 403):
            return True

    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code in (401, 403):
        return True

    cls_name = type(exc).__name__
    if cls_name in {"GatedRepoError", "RepositoryNotFoundError"}:
        return True

    if isinstance(exc, AttributeError) and "'NoneType' object has no attribute 'eval'" in str(exc):
        return True

    lowered = str(exc).lower()
    gated_markers = (
        "gated repo",
        "gated model",
        "accept the user conditions",
        "401 client error",
        "403 client error",
        "cannot access gated",
        "private or gated",
    )
    return any(marker in lowered for marker in gated_markers)


def _default_pipeline_factory(
    checkpoint_path: str,
    *,
    use_auth_token: str,
    cache_dir: Path | None = None,
) -> Any:
    from pyannote.audio import Pipeline

    kwargs: dict[str, Any] = {"use_auth_token": use_auth_token}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    return Pipeline.from_pretrained(checkpoint_path, **kwargs)


def _default_embedding_factory(
    model_name: str,
    *,
    use_auth_token: str,
    device: Any,
) -> Any:
    from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding

    return PretrainedSpeakerEmbedding(
        model_name,
        device=device,
        use_auth_token=use_auth_token,
    )


def _cuda_probe_reason(probe: CudaProbeResult) -> str | None:
    if probe.error:
        return probe.error
    if not probe.torch_available:
        return "torch.cuda.is_available() returned False"
    return None


def _validate_audio_1d(audio: np.ndarray, *, sample_rate: int, expected_rate: int) -> np.ndarray:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    if sample_rate != expected_rate:
        raise ValueError(
            f"PyannoteDiarizer requires {expected_rate} Hz audio, got {sample_rate} Hz"
        )
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"audio must be a 1D array, got {arr.ndim}D")
    if arr.size > 0 and not np.isfinite(arr).all():
        raise ValueError("audio must contain only finite values (no NaN or Inf)")
    return arr


def _validate_speaker_count(value: int | None, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _default_embedding_speech_detector(
    audio: np.ndarray,
    *,
    sampling_rate: int = TARGET_SAMPLE_RATE,
) -> list[dict[str, int]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    # min_silence_duration_ms=200 splits internal pauses (default 2000ms would keep them)
    vad_options = VadOptions(
        threshold=0.45,
        neg_threshold=0.30,
        min_speech_duration_ms=120,
        min_silence_duration_ms=200,
        speech_pad_ms=40,
    )
    return get_speech_timestamps(
        audio,
        vad_options=vad_options,
        sampling_rate=sampling_rate,
    )


def _slice_speech_timestamps(
    audio: np.ndarray,
    timestamps: list[dict[str, int]],
) -> np.ndarray:
    """Sort, merge overlapping speech timestamps, and concatenate active speech spans."""
    if audio.size == 0 or not timestamps:
        return np.empty((0,), dtype=np.float32)

    spans: list[tuple[int, int]] = []
    for item in timestamps:
        if not isinstance(item, dict):
            continue
        raw_start = item.get("start")
        raw_end = item.get("end")
        if (
            isinstance(raw_start, bool)
            or isinstance(raw_end, bool)
            or not isinstance(raw_start, (int, np.integer))
            or not isinstance(raw_end, (int, np.integer))
        ):
            continue
        start = max(0, min(audio.size, int(raw_start)))
        end = max(0, min(audio.size, int(raw_end)))
        if end > start:
            spans.append((start, end))

    if not spans:
        return np.empty((0,), dtype=np.float32)

    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    if len(merged) == 1:
        start, end = merged[0]
        return np.asarray(audio[start:end], dtype=np.float32)
    return np.concatenate([audio[s:e] for s, e in merged]).astype(np.float32, copy=False)


def _trim_edge_silence(
    audio: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 20.0,
    abs_rms_floor: float = 1e-3,
    rel_rms_ratio: float = 0.05,
    pad_frames: int = 1,
    min_internal_pause_ms: float = 200.0,
) -> np.ndarray:
    """Remove leading/trailing silence and long internal pauses via adaptive RMS."""
    if audio.size == 0:
        return np.empty((0,), dtype=np.float32)

    frame_samples = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    if audio.size < frame_samples:
        rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
        if rms < abs_rms_floor:
            return np.empty((0,), dtype=np.float32)
        return audio

    num_full = audio.size // frame_samples
    frames = audio[: num_full * frame_samples].reshape(num_full, frame_samples)
    frame_rms = np.sqrt(np.mean(np.square(frames.astype(np.float64)), axis=1))
    remainder = audio.size % frame_samples
    if remainder:
        tail = audio[num_full * frame_samples :]
        tail_rms = float(np.sqrt(np.mean(np.square(tail.astype(np.float64)))))
        frame_rms = np.append(frame_rms, tail_rms)

    peak_rms = float(np.max(frame_rms))
    if peak_rms < abs_rms_floor:
        return np.empty((0,), dtype=np.float32)

    active_threshold = max(abs_rms_floor, peak_rms * rel_rms_ratio)
    active_indices = np.flatnonzero(frame_rms >= active_threshold)
    if active_indices.size == 0:
        return np.empty((0,), dtype=np.float32)

    num_frames = int(frame_rms.size)
    min_pause_frames = max(1, int(round(min_internal_pause_ms / frame_ms)))

    spans: list[tuple[int, int]] = []
    span_start = int(active_indices[0])
    span_end = span_start
    for idx_val in active_indices[1:]:
        idx = int(idx_val)
        if idx - span_end - 1 >= min_pause_frames:
            spans.append((span_start, span_end))
            span_start = idx
        span_end = idx
    spans.append((span_start, span_end))

    padded_spans: list[tuple[int, int]] = []
    for s_frame, e_frame in spans:
        ps = max(0, s_frame - pad_frames)
        pe = min(num_frames - 1, e_frame + pad_frames)
        if padded_spans and ps <= padded_spans[-1][1] + 1:
            padded_spans[-1] = (padded_spans[-1][0], max(padded_spans[-1][1], pe))
        else:
            padded_spans.append((ps, pe))

    if len(padded_spans) == 1:
        first_frame, last_frame = padded_spans[0]
        start_sample = first_frame * frame_samples
        end_sample = min(audio.size, (last_frame + 1) * frame_samples)
        return audio[start_sample:end_sample]

    chunks = [
        audio[s_frame * frame_samples : min(audio.size, (e_frame + 1) * frame_samples)]
        for s_frame, e_frame in padded_spans
    ]
    return np.concatenate(chunks).astype(np.float32, copy=False)


class PyannoteDiarizer:
    """Local pyannote.audio diarization and speaker embedding extractor."""

    def __init__(
        self,
        config: DiarizationConfig | None = None,
        *,
        pipeline_factory: PipelineFactory | None = None,
        embedding_factory: EmbeddingFactory | None = None,
        speech_detector: SpeechDetector | None = None,
        cuda_bootstrapper: Callable[[], Any] = bootstrap_cuda_libraries,
        cuda_probe: Callable[[], CudaProbeResult] = probe_cuda_runtime,
    ) -> None:
        self._config = config or DiarizationConfig()
        self._pipeline_factory = pipeline_factory or _default_pipeline_factory
        self._embedding_factory = embedding_factory or _default_embedding_factory
        self._speech_detector = speech_detector or _default_embedding_speech_detector
        self._cuda_bootstrapper = cuda_bootstrapper
        self._cuda_probe = cuda_probe

        self._pipeline: Any = None
        self._embedding_extractor: Any = None
        self._device_resolution: DiarizationDeviceResolution | None = None
        self._model_load_time_s: float | None = None

    @property
    def config(self) -> DiarizationConfig:
        """Return the diarization configuration."""
        return self._config

    @property
    def is_loaded(self) -> bool:
        """Return True when both pipeline and embedding extractor are initialized."""
        return self._pipeline is not None and self._embedding_extractor is not None

    @property
    def device_resolution(self) -> DiarizationDeviceResolution | None:
        """Return resolved device metadata, or None before ``load()``."""
        return self._device_resolution

    @property
    def model_load_time_s(self) -> float | None:
        """Elapsed time in seconds spent loading pyannote models, or None before ``load()``."""
        return self._model_load_time_s

    def _resolve_initial_device(self) -> tuple[DeviceType, bool, str | None]:
        if self._config.device == "cpu":
            return "cpu", False, None

        self._cuda_bootstrapper()
        probe = self._cuda_probe()
        reason = _cuda_probe_reason(probe)
        if reason is None:
            return "cuda", False, None

        if self._config.auto_fallback_to_cpu:
            logger.warning(
                "CUDA unavailable for pyannote.audio (%s). Falling back to CPU.",
                reason,
            )
            return "cpu", True, reason

        raise DiarizationLoadError(
            f"CUDA is not ready for pyannote.audio ({reason}). "
            "Run with --device cpu to use CPU mode."
        )

    def _load_pipeline(self, token: str) -> Any:
        try:
            pipeline = self._pipeline_factory(
                self._config.pipeline_model,
                use_auth_token=token,
                cache_dir=self._config.cache_dir,
            )
        except DiarizationError:
            raise
        except Exception as exc:
            detail = _sanitize_error_text(str(exc), token)
            cause = _safe_cause(exc, token)
            if _is_gated_access_exception(exc):
                raise GatedModelAccessError(
                    _gated_access_message(self._config.pipeline_model, detail)
                ) from cause
            raise DiarizationLoadError(
                f"Failed to load pyannote pipeline '{self._config.pipeline_model}': {detail}"
            ) from cause

        if pipeline is None:
            raise GatedModelAccessError(_gated_access_message(self._config.pipeline_model))
        return pipeline

    def _move_pipeline_to_device(
        self,
        pipeline: Any,
        *,
        active_device: DeviceType,
        fell_back_to_cpu: bool,
        fallback_reason: str | None,
        token: str,
    ) -> tuple[DeviceType, bool, str | None]:
        import torch

        try:
            pipeline.to(torch.device(active_device))
            return active_device, fell_back_to_cpu, fallback_reason
        except Exception as exc:
            detail = _sanitize_error_text(str(exc), token)
            if active_device == "cuda" and self._config.auto_fallback_to_cpu:
                reason = f"Failed to move pyannote pipeline to CUDA: {detail}"
                logger.warning("%s. Falling back to CPU.", reason)
                try:
                    pipeline.to(torch.device("cpu"))
                except Exception as cpu_exc:
                    cpu_detail = _sanitize_error_text(str(cpu_exc), token)
                    raise DiarizationLoadError(
                        f"{reason}; CPU fallback also failed: {cpu_detail}"
                    ) from _safe_cause(cpu_exc, token)
                return "cpu", True, reason

            hint = " Run with --device cpu to use CPU mode." if active_device == "cuda" else ""
            raise DiarizationLoadError(
                f"Failed to move pyannote pipeline '{self._config.pipeline_model}' "
                f"to {active_device}: {detail}.{hint}"
            ) from _safe_cause(exc, token)

    def _resolve_embedding_extractor(
        self,
        pipeline: Any,
        *,
        active_device: DeviceType,
        fell_back_to_cpu: bool,
        fallback_reason: str | None,
        token: str,
    ) -> tuple[Any, DeviceType, bool, str | None]:
        import torch

        if self._config.embedding_model is None:
            extractor = getattr(pipeline, "_embedding", None)
            if extractor is None or not callable(extractor):
                raise DiarizationLoadError(
                    f"Loaded pipeline '{self._config.pipeline_model}' does not expose a usable "
                    "internal '_embedding' extractor. Configure DIARIZATION_EMBEDDING_MODEL."
                )
            return extractor, active_device, fell_back_to_cpu, fallback_reason

        try:
            extractor = self._embedding_factory(
                self._config.embedding_model,
                use_auth_token=token,
                device=torch.device(active_device),
            )
        except DiarizationError:
            raise
        except Exception as exc:
            detail = _sanitize_error_text(str(exc), token)
            cause = _safe_cause(exc, token)
            if _is_gated_access_exception(exc):
                raise GatedModelAccessError(
                    _gated_access_message(self._config.embedding_model, detail)
                ) from cause
            if active_device == "cuda" and self._config.auto_fallback_to_cpu:
                reason = f"Failed to load embedding model on CUDA: {detail}"
                logger.warning("%s. Falling back to CPU.", reason)
                try:
                    pipeline.to(torch.device("cpu"))
                    extractor = self._embedding_factory(
                        self._config.embedding_model,
                        use_auth_token=token,
                        device=torch.device("cpu"),
                    )
                except Exception as cpu_exc:
                    cpu_detail = _sanitize_error_text(str(cpu_exc), token)
                    raise DiarizationLoadError(
                        f"{reason}; CPU fallback also failed: {cpu_detail}"
                    ) from _safe_cause(cpu_exc, token)
                if extractor is None or not callable(extractor):
                    raise GatedModelAccessError(
                        _gated_access_message(self._config.embedding_model)
                    ) from cause
                return extractor, "cpu", True, reason

            hint = " Run with --device cpu to use CPU mode." if active_device == "cuda" else ""
            raise DiarizationLoadError(
                f"Failed to load embedding model '{self._config.embedding_model}' "
                f"on {active_device}: {detail}.{hint}"
            ) from cause

        if extractor is None:
            raise GatedModelAccessError(_gated_access_message(self._config.embedding_model))
        if not callable(extractor):
            raise DiarizationLoadError(
                f"Embedding model '{self._config.embedding_model}' did not return a callable."
            )
        return extractor, active_device, fell_back_to_cpu, fallback_reason

    def load(self) -> DiarizationDeviceResolution:
        """Load the pyannote pipeline and speaker embedding extractor."""
        if (
            self._pipeline is not None
            and self._embedding_extractor is not None
            and self._device_resolution is not None
        ):
            return self._device_resolution

        token = self._config.get_hf_token()
        if not token:
            urls = " and ".join(GATED_MODEL_URLS)
            raise MissingHFTokenError(
                "HF_TOKEN is required to load pyannote.audio models. "
                f"Set HF_TOKEN in .env after accepting the licenses at {urls}."
            )

        start_t = time.perf_counter()
        active_device, fell_back_to_cpu, fallback_reason = self._resolve_initial_device()
        pipeline = self._load_pipeline(token)
        active_device, fell_back_to_cpu, fallback_reason = self._move_pipeline_to_device(
            pipeline,
            active_device=active_device,
            fell_back_to_cpu=fell_back_to_cpu,
            fallback_reason=fallback_reason,
            token=token,
        )
        extractor, active_device, fell_back_to_cpu, fallback_reason = (
            self._resolve_embedding_extractor(
                pipeline,
                active_device=active_device,
                fell_back_to_cpu=fell_back_to_cpu,
                fallback_reason=fallback_reason,
                token=token,
            )
        )

        self._pipeline = pipeline
        self._embedding_extractor = extractor
        self._model_load_time_s = max(0.0, time.perf_counter() - start_t)
        self._device_resolution = DiarizationDeviceResolution(
            requested_device=self._config.device,
            active_device=active_device,
            pipeline_model=self._config.pipeline_model,
            embedding_model=self._config.embedding_model,
            fell_back_to_cpu=fell_back_to_cpu,
            fallback_reason=fallback_reason,
        )
        return self._device_resolution

    def _extract_active_speech(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> tuple[np.ndarray, Literal["vad", "rms"], str | None]:
        if self._config.use_vad_for_embeddings:
            try:
                timestamps = self._speech_detector(audio, sampling_rate=sample_rate)
            except Exception as exc:
                token = self._config.get_hf_token()
                detail = _sanitize_error_text(str(exc), token)
                logger.debug(
                    "VAD speech detection failed during embedding extraction; "
                    "falling back to RMS (%s: %s)",
                    type(exc).__name__,
                    detail,
                )
            else:
                active = _slice_speech_timestamps(audio, timestamps)
                if active.size == 0:
                    return active, "vad", "vad_no_speech"
                return active, "vad", None

        trimmed = _trim_edge_silence(audio, sample_rate)
        if trimmed.size == 0:
            return trimmed, "rms", "silence_only"
        return trimmed, "rms", None

    def extract_embedding_result(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> ExtractedEmbedding | None:
        """Extract an L2-normalized speaker embedding together with active speech duration."""
        arr = _validate_audio_1d(
            audio,
            sample_rate=sample_rate,
            expected_rate=self._config.sample_rate,
        )
        if arr.size == 0:
            logger.debug(
                "Skipping speaker embedding extraction (reason=empty_audio, "
                "raw_duration_s=0.000, active_duration_s=0.000, speech_source=none)"
            )
            return None

        raw_duration_s = arr.size / sample_rate
        if raw_duration_s < self._config.min_embedding_duration_s:
            logger.debug(
                "Skipping speaker embedding extraction (reason=raw_below_min_duration, "
                "raw_duration_s=%.3f, active_duration_s=0.000, speech_source=none, "
                "min_embedding_duration_s=%.3f)",
                raw_duration_s,
                self._config.min_embedding_duration_s,
            )
            return None

        active_audio, speech_source, empty_reason = self._extract_active_speech(arr, sample_rate)
        active_duration_s = active_audio.size / sample_rate
        if active_audio.size == 0 or active_duration_s < self._config.min_embedding_duration_s:
            reason = empty_reason or "active_below_min_duration"
            logger.debug(
                "Skipping speaker embedding extraction (reason=%s, "
                "raw_duration_s=%.3f, active_duration_s=%.3f, speech_source=%s, "
                "min_embedding_duration_s=%.3f)",
                reason,
                raw_duration_s,
                active_duration_s,
                speech_source,
                self._config.min_embedding_duration_s,
            )
            return None

        if self._embedding_extractor is None:
            self.load()

        min_num_samples = getattr(self._embedding_extractor, "min_num_samples", None)
        if (
            isinstance(min_num_samples, int)
            and not isinstance(min_num_samples, bool)
            and min_num_samples > 0
            and active_audio.size < min_num_samples
        ):
            logger.debug(
                "Skipping speaker embedding extraction (reason=below_min_num_samples, "
                "raw_duration_s=%.3f, active_duration_s=%.3f, speech_source=%s, "
                "active_samples=%d, min_num_samples=%d)",
                raw_duration_s,
                active_duration_s,
                speech_source,
                active_audio.size,
                min_num_samples,
            )
            return None

        import torch

        waveform_3d = torch.from_numpy(
            np.ascontiguousarray(active_audio, dtype=np.float32)
        ).reshape(1, 1, -1)
        audio_file = {"waveform": waveform_3d.squeeze(0), "sample_rate": sample_rate}
        try:
            with torch.inference_mode():
                if _is_inference_extractor(self._embedding_extractor):
                    raw = self._embedding_extractor(audio_file)
                else:
                    try:
                        raw = self._embedding_extractor(waveform_3d)
                    except (TypeError, KeyError, ValueError):
                        raw = self._embedding_extractor(audio_file)
        except EmbeddingExtractionError:
            raise
        except Exception as exc:
            token = self._config.get_hf_token()
            detail = _sanitize_error_text(str(exc), token)
            raise EmbeddingExtractionError(
                f"Speaker embedding extraction failed: {detail}"
            ) from _safe_cause(exc, token)

        try:
            vector = _to_numpy(raw)
            if vector.ndim == 2 and vector.shape[0] == 1:
                vector = vector[0]
            embedding = normalize_embedding(vector)
        except Exception as exc:
            token = self._config.get_hf_token()
            detail = _sanitize_error_text(str(exc), token)
            raise EmbeddingExtractionError(
                f"Speaker embedding extractor returned invalid embedding: {detail}"
            ) from _safe_cause(exc, token)

        logger.debug(
            "Extracted speaker embedding (raw_duration_s=%.3f, active_duration_s=%.3f, "
            "speech_source=%s, embedding_dim=%d)",
            raw_duration_s,
            active_duration_s,
            speech_source,
            embedding.shape[0],
        )
        return ExtractedEmbedding(
            embedding=embedding,
            raw_duration_s=raw_duration_s,
            active_duration_s=active_duration_s,
            speech_source=speech_source,
        )

    def extract_embedding(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> np.ndarray | None:
        """Extract an L2-normalized float32 speaker embedding from 1D mono audio.

        Returns ``None`` safely when audio is empty or shorter than the minimum duration
        required by configuration or the underlying embedding model.
        """
        result = self.extract_embedding_result(audio, sample_rate=sample_rate)
        return result.embedding if result is not None else None

    def diarize_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[SpeakerTurn]:
        """Run full pyannote speaker diarization on a 1D mono audio array."""
        arr = _validate_audio_1d(
            audio,
            sample_rate=sample_rate,
            expected_rate=self._config.sample_rate,
        )
        _validate_speaker_count(num_speakers, "num_speakers")
        _validate_speaker_count(min_speakers, "min_speakers")
        _validate_speaker_count(max_speakers, "max_speakers")
        if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
            raise ValueError(
                f"min_speakers ({min_speakers}) cannot exceed max_speakers ({max_speakers})"
            )

        if arr.size == 0:
            return []

        if self._pipeline is None:
            self.load()

        import torch

        waveform_2d = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)
        pipeline_kwargs: dict[str, Any] = {"return_embeddings": True}
        if num_speakers is not None:
            pipeline_kwargs["num_speakers"] = num_speakers
        if min_speakers is not None:
            pipeline_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            pipeline_kwargs["max_speakers"] = max_speakers

        try:
            with torch.inference_mode():
                output = self._pipeline(
                    {"waveform": waveform_2d, "sample_rate": sample_rate},
                    **pipeline_kwargs,
                )
        except DiarizationError:
            raise
        except Exception as exc:
            token = self._config.get_hf_token()
            detail = _sanitize_error_text(str(exc), token)
            raise DiarizationError(
                f"pyannote diarization failed: {detail}"
            ) from _safe_cause(exc, token)

        if isinstance(output, tuple) and len(output) == 2:
            diarization, raw_embeddings = output
        else:
            diarization, raw_embeddings = output, None

        label_embeddings: dict[str, np.ndarray | None] = {}
        if raw_embeddings is not None:
            embeddings_arr = _to_numpy(raw_embeddings)
            labels = list(diarization.labels())
            for idx, label in enumerate(labels):
                if embeddings_arr.ndim == 2 and idx < embeddings_arr.shape[0]:
                    try:
                        label_embeddings[str(label)] = normalize_embedding(embeddings_arr[idx])
                    except ValueError:
                        label_embeddings[str(label)] = None

        turns: list[SpeakerTurn] = []
        for segment, _, label in diarization.itertracks(yield_label=True):
            start_s = max(0.0, float(segment.start))
            end_s = max(start_s, float(segment.end))
            label_str = str(label)
            turns.append(
                SpeakerTurn(
                    start_s=start_s,
                    end_s=end_s,
                    local_speaker=label_str,
                    embedding=label_embeddings.get(label_str),
                )
            )

        turns.sort(key=lambda turn: (turn.start_s, turn.end_s, turn.local_speaker))
        return turns
