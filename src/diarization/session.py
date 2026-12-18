"""Online speaker diarization session with voice enrollment, retroactive updates and fallback.

Known limitations
-----------------
- Single-channel mixed meeting audio with overlapping speech (two or more participants
  talking simultaneously) degrades speaker embedding purity and diarization accuracy.
- Acoustically similar voices (e.g. similar vocal timbre or microphone coloration) may be
  merged or swapped; calibrate ``similarity_threshold`` (typically within 0.45-0.65)
  empirically for the target environment.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import Any

from diarization.engine import PyannoteDiarizer
from diarization.models import (
    DiarizationConfig,
    DiarizationDeviceResolution,
    DiarizationLoadError,
    DiarizationStatusEvent,
    DiarizedSegment,
    EmbeddingExtractionError,
    GatedModelAccessError,
    MissingHFTokenError,
    VoiceDetectedEvent,
    VoiceProfile,
    VoiceRenamedEvent,
)
from diarization.voices import VoiceRegistry
from transcription.models import TranscribedSegment

logger = logging.getLogger(__name__)

SegmentCallback = Callable[[DiarizedSegment], Any]
VoiceDetectedCallback = Callable[[VoiceDetectedEvent], Any]
VoiceRenamedCallback = Callable[[VoiceRenamedEvent], Any]
StatusCallback = Callable[[DiarizationStatusEvent], Any]


def _classify_load_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, MissingHFTokenError):
        return (
            "missing_hf_token",
            "Set HF_TOKEN in .env (see .env.example) after accepting the pyannote model "
            "licenses on Hugging Face.",
        )
    if isinstance(exc, GatedModelAccessError):
        return (
            "gated_model_access",
            "Accept the user conditions for pyannote/speaker-diarization-3.1 and "
            "pyannote/segmentation-3.0 on Hugging Face and verify HF_TOKEN.",
        )
    return (
        "diarization_load_failed",
        "Check CUDA/CPU runtime or run with --device cpu; transcription continues without "
        "speaker identification in degraded mode.",
    )


def _invoke_sync_callback(callback: Callable[[Any], Any] | None, payload: Any) -> None:
    if callback is None:
        return
    result = callback(payload)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError("Async callbacks require using the async session methods.")


async def _invoke_async_callback(callback: Callable[[Any], Any] | None, payload: Any) -> None:
    if callback is None:
        return
    result = callback(payload)
    if inspect.isawaitable(result):
        await result


class SpeakerDiarizationSession:
    """Stateful meeting diarization session connecting pyannote, voice registry and history.

    Tracks all ``DiarizedSegment`` items emitted during a meeting so that enrolling or
    renaming a voice updates both future utterances and all prior segments retroactively.
    When ``allow_degraded_mode`` is enabled, missing HF credentials or model load failures
    transition the session into degraded mode so basic transcription can proceed uninterrupted.
    """

    def __init__(
        self,
        config: DiarizationConfig | None = None,
        *,
        diarizer: PyannoteDiarizer | None = None,
        registry: VoiceRegistry | None = None,
        on_segment: SegmentCallback | None = None,
        on_voice_detected: VoiceDetectedCallback | None = None,
        on_voice_renamed: VoiceRenamedCallback | None = None,
        on_status: StatusCallback | None = None,
    ) -> None:
        self._config = config or (
            diarizer.config if diarizer is not None else DiarizationConfig()
        )
        self._diarizer = diarizer or PyannoteDiarizer(self._config)
        self._registry = registry or VoiceRegistry(
            similarity_threshold=self._config.similarity_threshold,
            min_new_voice_duration_s=self._config.min_new_voice_duration_s,
            short_segment_similarity_threshold=self._config.short_segment_similarity_threshold,
            new_voice_confirmation_count=self._config.new_voice_confirmation_count,
            instant_new_voice_similarity_threshold=(
                self._config.instant_new_voice_similarity_threshold
            ),
            instant_new_voice_duration_s=self._config.instant_new_voice_duration_s,
            voice_label_prefix=self._config.voice_label_prefix,
        )
        self._on_segment = on_segment
        self._on_voice_detected = on_voice_detected
        self._on_voice_renamed = on_voice_renamed
        self._on_status = on_status

        self._lock = asyncio.Lock()
        self._segments: list[DiarizedSegment] = []
        self._is_degraded: bool = False
        self._degraded_reason: str | None = None

    @property
    def config(self) -> DiarizationConfig:
        """Return the active diarization configuration."""
        return self._config

    @property
    def diarizer(self) -> PyannoteDiarizer:
        """Return the underlying pyannote diarization engine."""
        return self._diarizer

    @property
    def registry(self) -> VoiceRegistry:
        """Return the session's ``VoiceRegistry``."""
        return self._registry

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying diarizer models are loaded."""
        return self._diarizer.is_loaded

    @property
    def is_degraded(self) -> bool:
        """Return True when the session is running in degraded mode (no speaker separation)."""
        return self._is_degraded

    @property
    def degraded_reason(self) -> str | None:
        """Return the reason the session entered degraded mode, or None when healthy."""
        return self._degraded_reason

    @property
    def device_resolution(self) -> DiarizationDeviceResolution | None:
        """Return the resolved runtime device info once loaded."""
        return self._diarizer.device_resolution

    @property
    def segments(self) -> list[DiarizedSegment]:
        """Return a shallow copy of all diarized segments recorded in this session."""
        return list(self._segments)

    @property
    def voices(self) -> list[VoiceProfile]:
        """Return snapshots of all voices currently registered in this session."""
        return self._registry.list_voices()

    def set_similarity_threshold(self, threshold: float) -> None:
        """Update the cosine similarity threshold used for future speaker matches."""
        self._registry.set_similarity_threshold(threshold)

    def reset(self, *, clear_voices: bool = True) -> None:
        """Clear recorded segments and optionally reset all registered voice profiles."""
        self._segments.clear()
        if clear_voices:
            self._registry.reset()

    def _build_ready_status(
        self, resolution: DiarizationDeviceResolution
    ) -> DiarizationStatusEvent:
        message = (
            f"Speaker diarization ready on {resolution.active_device} "
            f"(model={resolution.pipeline_model})."
        )
        if resolution.fell_back_to_cpu and resolution.fallback_reason:
            message = f"{message} Fallback reason: {resolution.fallback_reason}"
        return DiarizationStatusEvent(
            status="ready",
            device=resolution.active_device,
            pipeline_model=resolution.pipeline_model,
            fell_back_to_cpu=resolution.fell_back_to_cpu,
            message=message,
        )

    def _handle_load_failure(
        self,
        exc: MissingHFTokenError | GatedModelAccessError | DiarizationLoadError,
    ) -> DiarizationStatusEvent:
        error_code, hint = _classify_load_error(exc)
        if self._config.allow_degraded_mode:
            self._is_degraded = True
            self._degraded_reason = str(exc)
            logger.warning(
                "Speaker diarization entered degraded mode (%s): %s",
                error_code,
                exc,
            )
            return DiarizationStatusEvent(
                status="degraded",
                pipeline_model=self._config.pipeline_model,
                error_code=error_code,
                message=str(exc),
                hint=hint,
            )

        return DiarizationStatusEvent(
            status="error",
            pipeline_model=self._config.pipeline_model,
            error_code=error_code,
            message=str(exc),
            hint=hint,
        )

    def load_sync(self) -> DiarizationDeviceResolution | None:
        """Synchronously load the diarization engine, entering degraded mode on error if allowed."""
        if self._diarizer.is_loaded and not self._is_degraded:
            return self._diarizer.device_resolution

        try:
            resolution = self._diarizer.load()
        except (MissingHFTokenError, GatedModelAccessError, DiarizationLoadError) as exc:
            status_event = self._handle_load_failure(exc)
            _invoke_sync_callback(self._on_status, status_event)
            if self._config.allow_degraded_mode:
                return None
            raise

        self._is_degraded = False
        self._degraded_reason = None
        _invoke_sync_callback(self._on_status, self._build_ready_status(resolution))
        return resolution

    async def load(self) -> DiarizationDeviceResolution | None:
        """Asynchronously load the diarization engine in a worker thread."""
        async with self._lock:
            resolution, status_event, load_error = await self._load_locked()

        if status_event is not None:
            await _invoke_async_callback(self._on_status, status_event)
        if load_error is not None:
            raise load_error
        return resolution

    async def _load_locked(
        self,
    ) -> tuple[
        DiarizationDeviceResolution | None,
        DiarizationStatusEvent | None,
        Exception | None,
    ]:
        if self._diarizer.is_loaded and not self._is_degraded:
            return self._diarizer.device_resolution, None, None

        try:
            resolution = await asyncio.to_thread(self._diarizer.load)
        except (MissingHFTokenError, GatedModelAccessError, DiarizationLoadError) as exc:
            status_event = self._handle_load_failure(exc)
            if self._config.allow_degraded_mode:
                return None, status_event, None
            return None, status_event, exc

        self._is_degraded = False
        self._degraded_reason = None
        return resolution, self._build_ready_status(resolution), None

    def _extract_embedding_for_segment(
        self,
        segment: TranscribedSegment,
    ) -> tuple[Any | None, float, float]:
        raw_duration_s = segment.duration_s
        extract_result = getattr(self._diarizer, "extract_embedding_result", None)
        if callable(extract_result):
            extracted = extract_result(segment.audio, segment.sample_rate)
            if extracted is None:
                return None, raw_duration_s, 0.0
            return extracted.embedding, extracted.raw_duration_s, extracted.active_duration_s

        embedding = self._diarizer.extract_embedding(segment.audio, segment.sample_rate)
        if embedding is None:
            return None, raw_duration_s, 0.0
        return embedding, raw_duration_s, raw_duration_s

    def _record_segment_with_embedding(
        self,
        segment: TranscribedSegment,
        embedding: Any | None,
        *,
        degraded: bool,
        raw_duration_s: float | None = None,
        active_duration_s: float | None = None,
    ) -> tuple[DiarizedSegment, VoiceDetectedEvent | None]:
        threshold = self._registry.similarity_threshold
        resolved_raw_s = segment.duration_s if raw_duration_s is None else raw_duration_s
        resolved_active_s = (
            (0.0 if degraded or embedding is None else resolved_raw_s)
            if active_duration_s is None
            else active_duration_s
        )
        if degraded or embedding is None:
            diarized = DiarizedSegment.from_transcribed_segment(
                segment,
                voice_id=None,
                speaker_name=self._config.unknown_speaker_label,
                similarity=None,
                is_new_voice=False,
                is_enrolled=False,
                degraded=degraded,
            )
            self._segments.append(diarized)
            logger.debug(
                "Diarized segment (segment_sequence=%d, raw_duration_s=%.3f, "
                "active_duration_s=%.3f, voice_id=%s, speaker_name=%r, similarity=%s, "
                "threshold=%.3f, decision=%s, is_new_voice=%s, centroid_updated=%s, degraded=%s)",
                diarized.sequence,
                resolved_raw_s,
                resolved_active_s,
                None,
                diarized.speaker_name,
                None,
                threshold,
                "degraded" if degraded else "no_embedding",
                False,
                False,
                degraded,
            )
            return diarized, None

        match = self._registry.identify_or_create(embedding, duration_s=resolved_active_s)
        if match is None:
            diarized = DiarizedSegment.from_transcribed_segment(
                segment,
                voice_id=None,
                speaker_name=self._config.unknown_speaker_label,
                similarity=None,
                is_new_voice=False,
                is_enrolled=False,
                degraded=False,
            )
            self._segments.append(diarized)
            logger.debug(
                "Diarized segment (segment_sequence=%d, raw_duration_s=%.3f, "
                "active_duration_s=%.3f, voice_id=%s, speaker_name=%r, similarity=%s, "
                "threshold=%.3f, decision=%s, is_new_voice=%s, centroid_updated=%s, degraded=%s)",
                diarized.sequence,
                resolved_raw_s,
                resolved_active_s,
                None,
                diarized.speaker_name,
                None,
                threshold,
                "skipped_short_empty_registry",
                False,
                False,
                False,
            )
            return diarized, None

        diarized = DiarizedSegment.from_transcribed_segment(
            segment,
            voice_id=match.voice_id,
            speaker_name=match.speaker_name,
            similarity=match.similarity,
            is_new_voice=match.is_new_voice,
            is_enrolled=match.is_enrolled,
            degraded=False,
        )
        self._segments.append(diarized)
        similarity_str = f"{match.similarity:.4f}" if match.similarity is not None else "None"
        logger.debug(
            "Diarized segment (segment_sequence=%d, raw_duration_s=%.3f, "
            "active_duration_s=%.3f, voice_id=%s, speaker_name=%r, similarity=%s, "
            "threshold=%.3f, decision=%s, is_new_voice=%s, centroid_updated=%s, degraded=%s)",
            diarized.sequence,
            resolved_raw_s,
            resolved_active_s,
            diarized.voice_id,
            diarized.speaker_name,
            similarity_str,
            threshold,
            match.decision,
            match.is_new_voice,
            match.centroid_updated,
            False,
        )

        voice_event: VoiceDetectedEvent | None = None
        if match.is_new_voice:
            voice_event = VoiceDetectedEvent(
                voice_id=match.voice_id,
                speaker_name=match.speaker_name,
                segment_sequence=diarized.sequence,
                t_ini=diarized.t_ini,
                t_fim=diarized.t_fim,
                sample_count=match.sample_count,
                is_enrolled=match.is_enrolled,
            )
        return diarized, voice_event

    def process_segment_sync(self, segment: TranscribedSegment) -> DiarizedSegment:
        """Synchronously identify the speaker for a ``TranscribedSegment`` and record it."""
        if not self._is_degraded and not self._diarizer.is_loaded:
            self.load_sync()

        if self._is_degraded:
            diarized, _ = self._record_segment_with_embedding(segment, None, degraded=True)
            _invoke_sync_callback(self._on_segment, diarized)
            return diarized

        try:
            embedding, raw_duration_s, active_duration_s = self._extract_embedding_for_segment(
                segment
            )
        except EmbeddingExtractionError as exc:
            if self._config.allow_degraded_mode:
                logger.warning(
                    "Embedding extraction failed for segment %d; emitting unknown speaker: %s",
                    segment.sequence,
                    exc,
                )
                diarized, _ = self._record_segment_with_embedding(segment, None, degraded=True)
                _invoke_sync_callback(self._on_segment, diarized)
                return diarized
            raise

        diarized, voice_event = self._record_segment_with_embedding(
            segment,
            embedding,
            degraded=False,
            raw_duration_s=raw_duration_s,
            active_duration_s=active_duration_s,
        )
        if voice_event is not None:
            _invoke_sync_callback(self._on_voice_detected, voice_event)
        _invoke_sync_callback(self._on_segment, diarized)
        return diarized

    async def process_segment(self, segment: TranscribedSegment) -> DiarizedSegment:
        """Asynchronously identify the speaker for a ``TranscribedSegment`` and record it."""
        status_event: DiarizationStatusEvent | None = None
        load_error: Exception | None = None
        voice_event: VoiceDetectedEvent | None = None
        diarized: DiarizedSegment | None = None

        async with self._lock:
            if not self._is_degraded and not self._diarizer.is_loaded:
                _, status_event, load_error = await self._load_locked()

            if load_error is None:
                if self._is_degraded:
                    diarized, _ = self._record_segment_with_embedding(segment, None, degraded=True)
                else:
                    try:
                        embedding, raw_duration_s, active_duration_s = await asyncio.to_thread(
                            self._extract_embedding_for_segment,
                            segment,
                        )
                    except EmbeddingExtractionError as exc:
                        if self._config.allow_degraded_mode:
                            logger.warning(
                                "Embedding extraction failed for segment %d; "
                                "emitting unknown speaker: %s",
                                segment.sequence,
                                exc,
                            )
                            diarized, _ = self._record_segment_with_embedding(
                                segment, None, degraded=True
                            )
                        else:
                            raise
                    else:
                        diarized, voice_event = self._record_segment_with_embedding(
                            segment,
                            embedding,
                            degraded=False,
                            raw_duration_s=raw_duration_s,
                            active_duration_s=active_duration_s,
                        )

        if status_event is not None:
            await _invoke_async_callback(self._on_status, status_event)
        if load_error is not None:
            raise load_error

        assert diarized is not None
        if voice_event is not None:
            await _invoke_async_callback(self._on_voice_detected, voice_event)
        await _invoke_async_callback(self._on_segment, diarized)
        return diarized

    def resolve_voice_id(self, voice_id: str | None) -> str | None:
        """Resolve a voice ID through any merge redirects to its canonical ID."""
        if voice_id is None:
            return None
        return self._registry.resolve_voice_id(voice_id)

    def _apply_enrollment(self, voice_id: str, name: str) -> VoiceRenamedEvent:
        source_id = voice_id.strip()
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("name must be a non-empty string")

        source_profile = self._registry.get_voice(source_id)
        if source_profile is None:
            from diarization.models import VoiceNotFoundError

            raise VoiceNotFoundError(f"Voice '{source_id}' was not found in the registry.")

        target_profile = self._registry.find_voice_by_name(
            cleaned_name,
            exclude_voice_id=source_id,
        )
        if target_profile is not None:
            previous_name = source_profile.speaker_name
            canonical_name = target_profile.display_name or cleaned_name
            if target_profile.display_name is None:
                self._registry.enroll_voice(target_profile.voice_id, canonical_name)
            merged_profile = self._registry.merge_voices(source_id, target_profile.voice_id)

            updated_sequences: list[int] = []
            for idx, segment in enumerate(self._segments):
                if segment.voice_id == source_id:
                    self._segments[idx] = replace(
                        segment,
                        voice_id=merged_profile.voice_id,
                        speaker_name=merged_profile.speaker_name,
                        is_enrolled=True,
                    )
                    updated_sequences.append(segment.sequence)
                elif segment.voice_id == merged_profile.voice_id and (
                    segment.speaker_name != merged_profile.speaker_name or not segment.is_enrolled
                ):
                    self._segments[idx] = replace(
                        segment,
                        speaker_name=merged_profile.speaker_name,
                        is_enrolled=True,
                    )
                    updated_sequences.append(segment.sequence)

            return VoiceRenamedEvent(
                voice_id=merged_profile.voice_id,
                previous_name=previous_name,
                new_name=merged_profile.speaker_name,
                updated_segment_sequences=tuple(updated_sequences),
                merged_from_voice_id=source_id,
                merged_into_voice_id=merged_profile.voice_id,
            )

        profile, previous_name = self._registry.enroll_voice(source_id, cleaned_name)

        updated_sequences = []
        for idx, segment in enumerate(self._segments):
            if segment.voice_id == profile.voice_id:
                self._segments[idx] = replace(
                    segment,
                    speaker_name=profile.speaker_name,
                    is_enrolled=True,
                )
                updated_sequences.append(segment.sequence)

        return VoiceRenamedEvent(
            voice_id=profile.voice_id,
            previous_name=previous_name,
            new_name=profile.speaker_name,
            updated_segment_sequences=tuple(updated_sequences),
        )

    def enroll_voice_sync(self, voice_id: str, name: str) -> VoiceRenamedEvent:
        """Synchronously enroll/rename a voice and update all matching past segments."""
        event = self._apply_enrollment(voice_id, name)
        _invoke_sync_callback(self._on_voice_renamed, event)
        return event

    async def enroll_voice(self, voice_id: str, name: str) -> VoiceRenamedEvent:
        """Asynchronously enroll/rename a voice and update all matching past segments."""
        async with self._lock:
            event = self._apply_enrollment(voice_id, name)
        await _invoke_async_callback(self._on_voice_renamed, event)
        return event

    async def process_stream(
        self,
        segments: AsyncIterator[TranscribedSegment],
    ) -> AsyncIterator[DiarizedSegment]:
        """Consume an async stream of ``TranscribedSegment`` items and yield diarized segments."""
        async for segment in segments:
            yield await self.process_segment(segment)
