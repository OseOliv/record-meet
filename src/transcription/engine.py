"""Local faster-whisper transcription engine with CUDA validation and CPU fallback."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from audio.processing import TARGET_SAMPLE_RATE
from config import DeviceType
from preflight import CudaProbeResult, probe_cuda_runtime
from runtime import bootstrap_cuda_libraries
from transcription.models import (
    AudioWindow,
    DeviceResolution,
    ModelLoadError,
    TranscribedSegment,
    TranscriptionConfig,
    TranscriptionError,
)

logger = logging.getLogger(__name__)

ModelFactory = Callable[..., Any]


def _default_model_factory(
    model_size_or_path: str,
    *,
    device: str,
    compute_type: str,
    cpu_threads: int = 0,
    download_root: str | None = None,
    local_files_only: bool = False,
) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_size_or_path,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        download_root=download_root,
        local_files_only=local_files_only,
    )


def _cuda_probe_issues(probe: CudaProbeResult, compute_type: str) -> list[str]:
    if probe.error:
        return [probe.error]

    issues: list[str] = []
    if not probe.torch_available:
        issues.append("torch.cuda.is_available() returned False")
    if probe.ct2_device_count <= 0:
        issues.append("ctranslate2 detected 0 CUDA devices")
    if probe.lib_errors:
        issues.append(f"CUDA shared library load error ({'; '.join(probe.lib_errors)})")

    valid_compute_types = (
        probe.ct2_compute_types | {"auto", "default"}
        if probe.ct2_compute_types
        else probe.ct2_compute_types
    )
    if probe.ct2_device_count > 0 and compute_type not in valid_compute_types:
        supported = ", ".join(sorted(probe.ct2_compute_types)) or "none"
        issues.append(
            f"compute_type '{compute_type}' not supported by ctranslate2 CUDA "
            f"(supported: {supported})"
        )
    return issues


class WhisperTranscriber:
    """Local STT engine backed by ``faster-whisper`` with GPU acceleration and CPU fallback."""

    def __init__(
        self,
        config: TranscriptionConfig | None = None,
        *,
        model_factory: ModelFactory | None = None,
        cuda_bootstrapper: Callable[[], Any] = bootstrap_cuda_libraries,
        cuda_probe: Callable[[], CudaProbeResult] = probe_cuda_runtime,
    ) -> None:
        self._config = config or TranscriptionConfig()
        self._model_factory = model_factory or _default_model_factory
        self._cuda_bootstrapper = cuda_bootstrapper
        self._cuda_probe = cuda_probe

        self._model: Any = None
        self._device_resolution: DeviceResolution | None = None
        self._model_load_time_s: float | None = None
        self._lock = threading.Lock()

    @property
    def config(self) -> TranscriptionConfig:
        """Return the transcription configuration."""
        return self._config

    @property
    def is_loaded(self) -> bool:
        """Return True when the Whisper model has been loaded."""
        return self._model is not None

    @property
    def device_resolution(self) -> DeviceResolution | None:
        """Return the resolved runtime device info, or None before ``load()``."""
        return self._device_resolution

    @property
    def model_load_time_s(self) -> float | None:
        """Elapsed time in seconds spent loading the model, or None before ``load()``."""
        return self._model_load_time_s

    def _instantiate_model(
        self,
        *,
        model_name: str,
        device: DeviceType,
        compute_type: str,
    ) -> Any:
        download_root = (
            str(self._config.download_root) if self._config.download_root is not None else None
        )
        return self._model_factory(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=self._config.cpu_threads,
            download_root=download_root,
            local_files_only=self._config.local_files_only,
        )

    def _load_cpu_fallback(self, *, reason: str, start_t: float) -> DeviceResolution:
        logger.warning(
            "CUDA unavailable for faster-whisper (%s). "
            "Falling back to CPU (model=%s, compute_type=%s).",
            reason,
            self._config.cpu_fallback_model,
            self._config.cpu_fallback_compute_type,
        )
        try:
            self._model = self._instantiate_model(
                model_name=self._config.cpu_fallback_model,
                device="cpu",
                compute_type=self._config.cpu_fallback_compute_type,
            )
        except Exception as exc:
            raise ModelLoadError(
                f"CUDA failed ({reason}) and CPU fallback "
                f"({self._config.cpu_fallback_model}/{self._config.cpu_fallback_compute_type}) "
                f"also failed: {exc}"
            ) from exc

        self._model_load_time_s = max(0.0, time.perf_counter() - start_t)
        self._device_resolution = DeviceResolution(
            requested_device="cuda",
            active_device="cpu",
            model_name=self._config.cpu_fallback_model,
            compute_type=self._config.cpu_fallback_compute_type,
            fell_back_to_cpu=True,
            fallback_reason=reason,
        )
        return self._device_resolution

    def load(self) -> DeviceResolution:
        """Load the configured Whisper model, applying CPU fallback on CUDA errors if enabled."""
        with self._lock:
            if self._model is not None and self._device_resolution is not None:
                return self._device_resolution

            start_t = time.perf_counter()

            if self._config.device == "cpu":
                try:
                    self._model = self._instantiate_model(
                        model_name=self._config.model_name,
                        device="cpu",
                        compute_type=self._config.compute_type,
                    )
                except Exception as exc:
                    raise ModelLoadError(
                        f"Failed to load Whisper model '{self._config.model_name}' on CPU "
                        f"(compute_type={self._config.compute_type}): {exc}"
                    ) from exc

                self._model_load_time_s = max(0.0, time.perf_counter() - start_t)
                self._device_resolution = DeviceResolution(
                    requested_device="cpu",
                    active_device="cpu",
                    model_name=self._config.model_name,
                    compute_type=self._config.compute_type,
                    fell_back_to_cpu=False,
                    fallback_reason=None,
                )
                return self._device_resolution

            self._cuda_bootstrapper()
            probe = self._cuda_probe()
            issues = _cuda_probe_issues(probe, self._config.compute_type)
            if issues:
                reason = "; ".join(issues)
                if self._config.auto_fallback_to_cpu:
                    return self._load_cpu_fallback(reason=reason, start_t=start_t)
                raise ModelLoadError(
                    f"CUDA is not ready for faster-whisper ({reason}). "
                    "Run with --device cpu to use CPU mode."
                )

            try:
                self._model = self._instantiate_model(
                    model_name=self._config.model_name,
                    device="cuda",
                    compute_type=self._config.compute_type,
                )
            except Exception as exc:
                reason = f"CUDA model load failed: {exc}"
                if self._config.auto_fallback_to_cpu:
                    return self._load_cpu_fallback(reason=reason, start_t=start_t)
                raise ModelLoadError(
                    f"Failed to load Whisper model '{self._config.model_name}' on CUDA "
                    f"(compute_type={self._config.compute_type}): {exc}. "
                    "Run with --device cpu to use CPU mode."
                ) from exc

            self._model_load_time_s = max(0.0, time.perf_counter() - start_t)
            self._device_resolution = DeviceResolution(
                requested_device="cuda",
                active_device="cuda",
                model_name=self._config.model_name,
                compute_type=self._config.compute_type,
                fell_back_to_cpu=False,
                fallback_reason=None,
            )
            return self._device_resolution

    def transcribe_window(
        self,
        window: AudioWindow,
        *,
        starting_sequence: int = 0,
    ) -> list[TranscribedSegment]:
        """Transcribe a single ``AudioWindow`` into timestamped ``TranscribedSegment`` objects."""
        if starting_sequence < 0:
            raise ValueError(f"starting_sequence must be >= 0, got {starting_sequence}")
        if window.sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(
                f"WhisperTranscriber requires {TARGET_SAMPLE_RATE} Hz audio, "
                f"got {window.sample_rate} Hz"
            )

        if self._model is None:
            self.load()

        if window.audio.size == 0:
            return []

        vad_parameters = self._config.vad.to_vad_options() if self._config.vad_filter else None

        t0 = time.perf_counter()
        try:
            with self._lock:
                raw_segments, info = self._model.transcribe(
                    window.audio,
                    language=self._config.language,
                    task="transcribe",
                    beam_size=self._config.beam_size,
                    condition_on_previous_text=self._config.condition_on_previous_text,
                    no_speech_threshold=self._config.no_speech_threshold,
                    vad_filter=self._config.vad_filter,
                    vad_parameters=vad_parameters,
                )
                materialized = list(raw_segments)
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"Whisper transcription failed: {exc}") from exc
        elapsed_s = max(0.0, time.perf_counter() - t0)

        detected_language = getattr(info, "language", None) or self._config.language
        audio_duration_s = window.audio.size / window.sample_rate

        valid_entries: list[tuple[Any, str, float, float]] = []
        for seg in materialized:
            text = (getattr(seg, "text", "") or "").strip()
            if not text:
                continue
            rel_start = max(0.0, min(float(seg.start), audio_duration_s))
            rel_end = max(rel_start, min(float(seg.end), audio_duration_s))
            valid_entries.append((seg, text, rel_start, rel_end))

        if not valid_entries:
            return []

        total_seg_duration_s = sum(
            rel_end - rel_start for _, _, rel_start, rel_end in valid_entries
        )
        results: list[TranscribedSegment] = []
        for idx, (seg, text, rel_start, rel_end) in enumerate(valid_entries):
            seg_duration = rel_end - rel_start
            if total_seg_duration_s > 0:
                seg_inference_s = elapsed_s * (seg_duration / total_seg_duration_s)
            else:
                seg_inference_s = elapsed_s / len(valid_entries)

            start_idx = max(0, min(int(round(rel_start * window.sample_rate)), window.audio.size))
            end_idx = max(
                start_idx,
                min(int(round(rel_end * window.sample_rate)), window.audio.size),
            )
            segment_audio = window.audio[start_idx:end_idx].copy()

            results.append(
                TranscribedSegment(
                    sequence=starting_sequence + idx,
                    t_ini=window.start_s + rel_start,
                    t_fim=window.start_s + rel_end,
                    text=text,
                    audio=segment_audio,
                    sample_rate=window.sample_rate,
                    language=detected_language,
                    avg_logprob=getattr(seg, "avg_logprob", None),
                    no_speech_prob=getattr(seg, "no_speech_prob", None),
                    inference_time_s=seg_inference_s,
                )
            )

        return results
