"""Recording session orchestrator connecting capture, transcription, diarization, DB and WS."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from audio.capture import PipeWireAudioCapture, SinkSwitchCallback
from audio.models import AudioCaptureConfig, AudioChunk, AudioSinkInfo
from config import Settings
from diarization.engine import PyannoteDiarizer
from diarization.models import (
    DiarizationConfig,
    DiarizationStatusEvent,
    VoiceDetectedEvent,
    VoiceNotFoundError,
    VoiceProfile,
)
from diarization.session import SpeakerDiarizationSession
from storage.models import MeetingNotFoundError, MeetingRecord, StorageError
from storage.repository import MeetingRepository
from transcription.engine import WhisperTranscriber
from transcription.models import TranscribedSegment, TranscriptionConfig
from transcription.pipeline import StreamingTranscriber
from web.schemas import (
    MeetingSummaryResponse,
    RecordingActionResponse,
    RecordingConflictError,
    RecordingNotActiveError,
    RecordingState,
    ResourceNotFoundError,
    ServiceUnavailableError,
    SinkInfoResponse,
    StatusResponse,
    VoiceEnrollmentResponse,
    VoiceResponse,
    sanitize_web_error,
)
from web.ws import (
    WebSocketManager,
    build_error_event,
    build_segment_event,
    build_status_event,
    build_voice_detected_event,
    build_voice_renamed_event,
)

logger = logging.getLogger(__name__)

CaptureFactory = Callable[[AudioCaptureConfig, SinkSwitchCallback | None], Any]
TranscriberFactory = Callable[[TranscriptionConfig, WhisperTranscriber | None], Any]
DiarizationSessionFactory = Callable[
    [
        DiarizationConfig,
        PyannoteDiarizer | None,
        Callable[[VoiceDetectedEvent], Any] | None,
        Callable[[DiarizationStatusEvent], Any] | None,
    ],
    Any,
]


def _default_capture_factory(
    config: AudioCaptureConfig,
    on_sink_change: SinkSwitchCallback | None,
) -> PipeWireAudioCapture:
    return PipeWireAudioCapture(config, on_sink_change=on_sink_change)


def _default_transcriber_factory(
    config: TranscriptionConfig,
    transcriber: WhisperTranscriber | None,
) -> StreamingTranscriber:
    return StreamingTranscriber(config, transcriber=transcriber)


def _default_diarization_session_factory(
    config: DiarizationConfig,
    diarizer: PyannoteDiarizer | None,
    on_voice_detected: Callable[[VoiceDetectedEvent], Any] | None,
    on_status: Callable[[DiarizationStatusEvent], Any] | None,
) -> SpeakerDiarizationSession:
    return SpeakerDiarizationSession(
        config,
        diarizer=diarizer,
        on_voice_detected=on_voice_detected,
        on_status=on_status,
    )


class RecordingSessionManager:
    """Coordinates a single local recording session across audio, ML, PostgreSQL and WebSocket."""

    def __init__(
        self,
        settings: Settings,
        *,
        repository: MeetingRepository | None = None,
        ws_manager: WebSocketManager | None = None,
        capture_factory: CaptureFactory | None = None,
        whisper_transcriber: WhisperTranscriber | None = None,
        pyannote_diarizer: PyannoteDiarizer | None = None,
        transcriber_factory: TranscriberFactory | None = None,
        diarization_session_factory: DiarizationSessionFactory | None = None,
        queue_maxsize: int = 128,
    ) -> None:
        if queue_maxsize < 1:
            raise ValueError(f"queue_maxsize must be >= 1, got {queue_maxsize}")

        self._settings = settings
        self._repository = repository
        self._ws_manager = ws_manager or WebSocketManager()
        self._capture_factory = capture_factory or _default_capture_factory
        self._transcriber_factory = transcriber_factory or _default_transcriber_factory
        self._diarization_session_factory = (
            diarization_session_factory or _default_diarization_session_factory
        )
        self._queue_maxsize = queue_maxsize

        self._transcription_config = TranscriptionConfig.from_settings(settings)
        self._diarization_config = DiarizationConfig.from_settings(settings)
        self._whisper_transcriber = whisper_transcriber or WhisperTranscriber(
            self._transcription_config
        )
        self._pyannote_diarizer = pyannote_diarizer or PyannoteDiarizer(self._diarization_config)

        self._state_lock = asyncio.Lock()
        self._enrollment_lock = asyncio.Lock()
        self._state: RecordingState = RecordingState.IDLE
        self._stop_future: asyncio.Future[RecordingActionResponse] | None = None

        self._database_available: bool = repository is not None
        self._database_error: str | None = None

        self._device: str = settings.device
        self._requested_device: str = settings.device
        self._fell_back_to_cpu: bool = False
        self._whisper_model: str = settings.effective_whisper_model
        self._whisper_compute_type: str = settings.effective_whisper_compute_type
        self._diarization_status: str = "idle"
        self._last_error: str | None = None
        self._pipeline_error: str | None = None

        self._active_meeting: MeetingRecord | None = None
        self._active_segment_count: int = 0
        self._active_save_wav: bool = False
        self._active_wav_path: str | None = None
        self._active_capture: Any | None = None
        self._active_transcriber: Any | None = None
        self._active_diarization: Any | None = None
        self._current_sink: AudioSinkInfo | None = None
        self._started_at: datetime | None = None
        self._started_monotonic: float | None = None

        self._chunk_queue: asyncio.Queue[AudioChunk | None] | None = None
        self._producer_task: asyncio.Task[None] | None = None
        self._consumer_task: asyncio.Task[None] | None = None

    @property
    def settings(self) -> Settings:
        """Return application settings."""
        return self._settings

    @property
    def ws_manager(self) -> WebSocketManager:
        """Return the WebSocket connection manager."""
        return self._ws_manager

    @property
    def repository(self) -> MeetingRepository | None:
        """Return the configured meeting repository, if available."""
        return self._repository

    @property
    def state(self) -> RecordingState:
        """Return the current recording lifecycle state."""
        return self._state

    @property
    def database_available(self) -> bool:
        """Return True when PostgreSQL storage is ready for use."""
        return self._database_available and self._repository is not None

    def set_repository(
        self,
        repository: MeetingRepository | None,
        *,
        available: bool | None = None,
        error: str | None = None,
    ) -> None:
        """Attach or update the repository and database availability state."""
        self._repository = repository
        is_available = repository is not None if available is None else available
        self._database_available = is_available and repository is not None
        self._database_error = sanitize_web_error(error, self._settings) if error else None
        if self._database_error and self._last_error is None:
            self._last_error = self._database_error

    def require_repository(self) -> MeetingRepository:
        """Return the active repository or raise ``ServiceUnavailableError``."""
        if not self.database_available or self._repository is None:
            detail = self._database_error or (
                "PostgreSQL storage is unavailable. Configure DATABASE_URL and ensure the "
                "database is reachable."
            )
            raise ServiceUnavailableError(sanitize_web_error(detail, self._settings))
        return self._repository

    def _current_voices(self) -> list[VoiceResponse]:
        diarization = self._active_diarization
        if diarization is None:
            return []
        voices = getattr(diarization, "voices", ())
        return [VoiceResponse.from_voice_profile(profile) for profile in voices]

    def _current_elapsed_s(self) -> float:
        if self._started_monotonic is None:
            return 0.0
        return round(max(0.0, time.monotonic() - self._started_monotonic), 3)

    def _active_meeting_summary(self) -> MeetingSummaryResponse | None:
        meeting = self._active_meeting
        if meeting is None:
            return None
        return MeetingSummaryResponse(
            id=meeting.id,
            data=meeting.data,
            titulo=meeting.titulo,
            wav_path=meeting.wav_path,
            segment_count=self._active_segment_count,
            voices=self._current_voices(),
        )

    def get_status(self) -> StatusResponse:
        """Return a snapshot of the current server and recording status."""
        voices = self._current_voices()
        sink = SinkInfoResponse.from_sink_info(self._current_sink) if self._current_sink else None
        return StatusResponse(
            state=self._state,
            device=self._device,
            requested_device=self._requested_device,
            fell_back_to_cpu=self._fell_back_to_cpu,
            whisper_model=self._whisper_model,
            whisper_compute_type=self._whisper_compute_type,
            diarization_status=self._diarization_status,
            database_available=self.database_available,
            hf_token_configured=self._settings.has_hf_token,
            save_wav_default=self._settings.save_wav,
            active_meeting=self._active_meeting_summary(),
            started_at=self._started_at,
            elapsed_s=self._current_elapsed_s(),
            sink=sink,
            voices=voices,
            last_error=self._last_error,
        )

    def build_status_snapshot_event(self) -> dict[str, Any]:
        """Build the initial ``status`` snapshot event sent to newly connected WS clients."""
        return build_status_event(
            event="snapshot",
            status=self.get_status(),
            save_wav=self._active_save_wav if self._active_meeting else self._settings.save_wav,
            wav_path=self._active_wav_path,
            include_voices=True,
        )

    def _build_wav_path(self) -> Path:
        utc_ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        short_uid = uuid.uuid4().hex[:8]
        return Path(self._settings.data_dir) / "recordings" / f"recording-{utc_ts}-{short_uid}.wav"

    async def start_recording(
        self,
        *,
        titulo: str | None = None,
        save_wav: bool | None = None,
    ) -> RecordingActionResponse:
        """Start a new live recording session."""
        async with self._state_lock:
            if self._state in (RecordingState.RECORDING, RecordingState.STOPPING):
                raise RecordingConflictError("A recording session is already active.")

            repo = self.require_repository()
            self._last_error = None
            self._pipeline_error = None

            effective_save_wav = self._settings.save_wav if save_wav is None else save_wav
            wav_path = self._build_wav_path() if effective_save_wav else None
            wav_path_str = str(wav_path) if wav_path is not None else None

            try:
                meeting = await asyncio.to_thread(
                    repo.create_meeting,
                    titulo=titulo,
                    wav_path=wav_path_str,
                )
            except StorageError as exc:
                safe_msg = sanitize_web_error(str(exc), self._settings)
                self._state = RecordingState.ERROR
                self._last_error = safe_msg
                await self._ws_manager.broadcast(
                    build_error_event(
                        code="database_error",
                        message=safe_msg,
                        state=RecordingState.ERROR,
                        recoverable=False,
                    )
                )
                raise ServiceUnavailableError(safe_msg) from exc

            # Instantiate AudioCaptureConfig directly so save_wav=False overrides settings.save_wav.
            audio_config = AudioCaptureConfig(wav_path=wav_path)
            capture = self._capture_factory(audio_config, self._handle_sink_change)

            try:
                await capture.start()
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await asyncio.shield(capture.stop())
                with contextlib.suppress(Exception):
                    await asyncio.shield(asyncio.to_thread(repo.delete_meeting, meeting.id))
                self._state = RecordingState.IDLE
                raise
            except Exception as exc:
                with contextlib.suppress(Exception):
                    await capture.stop()
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(repo.delete_meeting, meeting.id)

                safe_msg = sanitize_web_error(str(exc), self._settings)
                self._state = RecordingState.ERROR
                self._last_error = safe_msg
                await self._ws_manager.broadcast(
                    build_error_event(
                        code="audio_capture_failed",
                        message=safe_msg,
                        hint="Verify PipeWire is running and an audio output sink is available.",
                        state=RecordingState.ERROR,
                        recoverable=False,
                    )
                )
                raise ServiceUnavailableError(safe_msg) from exc

            transcriber = self._transcriber_factory(
                self._transcription_config,
                self._whisper_transcriber,
            )

            diarization_holder: list[Any] = []

            async def _on_voice_detected(event: VoiceDetectedEvent) -> None:
                diarization_ref = diarization_holder[0] if diarization_holder else None
                await self._handle_voice_detected(meeting.id, diarization_ref, event)

            async def _on_diarization_status(event: DiarizationStatusEvent) -> None:
                await self._handle_diarization_status(event)

            diarization = self._diarization_session_factory(
                self._diarization_config,
                self._pyannote_diarizer,
                _on_voice_detected,
                _on_diarization_status,
            )
            diarization_holder.append(diarization)

            queue: asyncio.Queue[AudioChunk | None] = asyncio.Queue(maxsize=self._queue_maxsize)

            self._active_meeting = meeting
            self._active_segment_count = 0
            self._active_save_wav = effective_save_wav
            self._active_wav_path = wav_path_str
            self._active_capture = capture
            self._active_transcriber = transcriber
            self._active_diarization = diarization
            self._current_sink = getattr(capture, "current_sink", None)
            self._started_at = datetime.now(UTC)
            self._started_monotonic = time.monotonic()
            self._chunk_queue = queue
            self._diarization_status = "loading"
            self._state = RecordingState.RECORDING

            self._producer_task = asyncio.create_task(
                self._producer_loop(capture, queue),
                name=f"record-meet-producer-{meeting.id}",
            )
            self._consumer_task = asyncio.create_task(
                self._consumer_loop(meeting.id, queue, transcriber, diarization),
                name=f"record-meet-consumer-{meeting.id}",
            )

            status = self.get_status()
            summary = MeetingSummaryResponse.from_meeting_record(meeting)

        await self._ws_manager.broadcast(
            build_status_event(
                event="recording_started",
                status=status,
                message=f"Recording started for '{meeting.titulo}'.",
                save_wav=effective_save_wav,
                wav_path=wav_path_str,
            )
        )
        return RecordingActionResponse(status=status, meeting=summary)

    async def stop_recording(self) -> RecordingActionResponse:
        """Stop the active recording, drain buffered audio and finalize persistence."""
        existing_future: asyncio.Future[RecordingActionResponse] | None = None

        async with self._state_lock:
            if self._state == RecordingState.STOPPING and self._stop_future is not None:
                existing_future = self._stop_future
            elif self._state != RecordingState.RECORDING or self._active_meeting is None:
                raise RecordingNotActiveError("No recording session is currently active.")
            else:
                self._state = RecordingState.STOPPING
                self._stop_future = asyncio.get_running_loop().create_future()
                stop_future = self._stop_future
                meeting = self._active_meeting
                capture = self._active_capture
                producer_task = self._producer_task
                consumer_task = self._consumer_task
                save_wav = self._active_save_wav
                wav_path = self._active_wav_path
                stopping_status = self.get_status()

        if existing_future is not None:
            return await asyncio.shield(existing_future)

        try:
            await self._ws_manager.broadcast(
                build_status_event(
                    event="recording_stopping",
                    status=stopping_status,
                    message=f"Stopping recording for '{meeting.titulo}'.",
                    save_wav=save_wav,
                    wav_path=wav_path,
                )
            )

            if capture is not None:
                try:
                    await capture.stop()
                except Exception as exc:
                    safe_msg = sanitize_web_error(str(exc), self._settings)
                    logger.warning("Error while stopping audio capture: %s", safe_msg)
                    self._pipeline_error = self._pipeline_error or safe_msg
                    self._last_error = self._last_error or safe_msg

            if producer_task is not None:
                try:
                    await producer_task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    safe_msg = sanitize_web_error(str(exc), self._settings)
                    logger.warning("Producer task terminated with error: %s", safe_msg)
                    self._pipeline_error = self._pipeline_error or safe_msg
                    self._last_error = self._last_error or safe_msg

            if consumer_task is not None:
                try:
                    await consumer_task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    safe_msg = sanitize_web_error(str(exc), self._settings)
                    logger.warning("Consumer task terminated with error: %s", safe_msg)
                    self._pipeline_error = self._pipeline_error or safe_msg
                    self._last_error = self._last_error or safe_msg

            summary = await self._load_final_meeting_summary(meeting)

            async with self._state_lock:
                self._clear_active_session_locked()

                if self._pipeline_error:
                    self._state = RecordingState.ERROR
                else:
                    self._state = RecordingState.IDLE

                final_status = self.get_status()
                response = RecordingActionResponse(status=final_status, meeting=summary)

                if not stop_future.done():
                    stop_future.set_result(response)
                self._stop_future = None

            await self._ws_manager.broadcast(
                build_status_event(
                    event="recording_stopped",
                    status=final_status,
                    message=f"Recording stopped for '{summary.titulo}'.",
                    save_wav=save_wav,
                    wav_path=wav_path,
                )
            )
            return response
        except BaseException as exc:
            try:
                if producer_task is not None and not producer_task.done():
                    producer_task.cancel()
                if consumer_task is not None and not consumer_task.done():
                    consumer_task.cancel()
                if capture is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(capture.stop())
                for task in (producer_task, consumer_task):
                    if task is not None and not task.done():
                        with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
                            await asyncio.wait_for(task, timeout=2.0)
            finally:
                self._clear_active_session_locked()
                self._state = RecordingState.ERROR
                if self._last_error is None:
                    self._last_error = (
                        "Recording stop was interrupted."
                        if isinstance(exc, asyncio.CancelledError)
                        else sanitize_web_error(str(exc), self._settings)
                    )
                if not stop_future.done():
                    stop_future.set_exception(exc)
                self._stop_future = None
            raise

    def _clear_active_session_locked(self) -> None:
        self._active_meeting = None
        self._active_segment_count = 0
        self._active_save_wav = False
        self._active_wav_path = None
        self._active_capture = None
        self._active_transcriber = None
        self._active_diarization = None
        self._current_sink = None
        self._started_at = None
        self._started_monotonic = None
        self._chunk_queue = None
        self._producer_task = None
        self._consumer_task = None

    async def _abort_active_session_on_error(
        self,
        *,
        code: str,
        message: str,
        caller_task: asyncio.Task[Any] | None,
    ) -> None:
        """Stop capture, cancel sibling pipeline task and transition to ERROR on fatal error."""
        async with self._state_lock:
            self._pipeline_error = self._pipeline_error or message
            self._last_error = message
            if self._state != RecordingState.RECORDING:
                # stop_recording() or the sibling task already owns teardown.
                already_owned = True
                capture = None
                sibling = None
                save_wav = self._active_save_wav
                wav_path = self._active_wav_path
            else:
                already_owned = False
                self._state = RecordingState.STOPPING
                capture = self._active_capture
                save_wav = self._active_save_wav
                wav_path = self._active_wav_path
                if caller_task is self._producer_task:
                    sibling = self._consumer_task
                elif caller_task is self._consumer_task:
                    sibling = self._producer_task
                else:
                    sibling = None

        if already_owned:
            await self._ws_manager.broadcast(
                build_error_event(
                    code=code,
                    message=message,
                    state=self._state,
                    recoverable=False,
                )
            )
            return

        try:
            if capture is not None:
                with contextlib.suppress(Exception):
                    await capture.stop()
            if sibling is not None and not sibling.done():
                sibling.cancel()
                with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
                    await asyncio.wait_for(sibling, timeout=2.0)
        finally:
            async with self._state_lock:
                self._clear_active_session_locked()
                self._state = RecordingState.ERROR
                error_status = self.get_status()

        await self._ws_manager.broadcast(
            build_error_event(
                code=code,
                message=message,
                state=RecordingState.ERROR,
                recoverable=False,
            )
        )
        await self._ws_manager.broadcast(
            build_status_event(
                event="error",
                status=error_status,
                message=message,
                save_wav=save_wav,
                wav_path=wav_path,
            )
        )

    async def _load_final_meeting_summary(
        self,
        fallback_meeting: MeetingRecord,
    ) -> MeetingSummaryResponse:
        if self._repository is not None and self._database_available:
            try:
                refreshed = await asyncio.to_thread(
                    self._repository.get_meeting,
                    fallback_meeting.id,
                    include_segments=False,
                    include_voices=True,
                )
                if refreshed is not None:
                    return MeetingSummaryResponse.from_meeting_record(refreshed)
            except Exception as exc:
                logger.warning(
                    "Failed to reload meeting summary after stop: %s",
                    sanitize_web_error(str(exc), self._settings),
                )

        return MeetingSummaryResponse(
            id=fallback_meeting.id,
            data=fallback_meeting.data,
            titulo=fallback_meeting.titulo,
            wav_path=fallback_meeting.wav_path,
            segment_count=self._active_segment_count,
            voices=self._current_voices(),
        )

    async def _producer_loop(
        self,
        capture: Any,
        queue: asyncio.Queue[AudioChunk | None],
    ) -> None:
        try:
            async for chunk in capture.chunks():
                if queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                    logger.warning(
                        "Audio chunk queue full (%d); dropped oldest chunk to avoid blocking.",
                        queue.maxsize,
                    )
                queue.put_nowait(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            safe_msg = sanitize_web_error(str(exc), self._settings)
            logger.error("Audio capture producer failed: %s", safe_msg)
            await self._abort_active_session_on_error(
                code="audio_capture_error",
                message=safe_msg,
                caller_task=asyncio.current_task(),
            )
        finally:
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(None)

    async def _consumer_loop(
        self,
        meeting_id: int,
        queue: asyncio.Queue[AudioChunk | None],
        transcriber: Any,
        diarization: Any,
    ) -> None:
        try:
            resolution = await transcriber.load()
            if resolution is not None:
                self._device = resolution.active_device
                self._requested_device = resolution.requested_device
                self._fell_back_to_cpu = resolution.fell_back_to_cpu
                self._whisper_model = resolution.model_name
                self._whisper_compute_type = resolution.compute_type
                message = (
                    f"Whisper ready on {resolution.active_device} "
                    f"(model={resolution.model_name}, compute_type={resolution.compute_type})."
                )
                if resolution.fell_back_to_cpu and resolution.fallback_reason:
                    message = f"{message} Fallback reason: {resolution.fallback_reason}"
                await self._ws_manager.broadcast(
                    build_status_event(
                        event="device_resolved",
                        status=self.get_status(),
                        message=sanitize_web_error(message, self._settings),
                    )
                )

            await diarization.load()
            if getattr(diarization, "is_degraded", False):
                self._diarization_status = "degraded"
            elif getattr(diarization, "is_loaded", False) and self._diarization_status == "loading":
                self._diarization_status = "ready"

            while True:
                item = await queue.get()
                if item is None:
                    break
                segments = await transcriber.process_chunk(item)
                for seg in segments:
                    await self._process_transcribed_segment(meeting_id, diarization, seg)

            flushed = await transcriber.flush()
            for seg in flushed:
                await self._process_transcribed_segment(meeting_id, diarization, seg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            safe_msg = sanitize_web_error(str(exc), self._settings)
            logger.error("Transcription/diarization pipeline failed: %s", safe_msg)
            await self._abort_active_session_on_error(
                code="pipeline_error",
                message=safe_msg,
                caller_task=asyncio.current_task(),
            )

    @staticmethod
    def _find_voice_profile(diarization: Any, voice_id: str | None) -> VoiceProfile | None:
        if diarization is None or not voice_id:
            return None
        for profile in getattr(diarization, "voices", ()):
            if profile.voice_id == voice_id:
                return profile
        return None

    async def _process_transcribed_segment(
        self,
        meeting_id: int,
        diarization: Any,
        segment: TranscribedSegment,
    ) -> None:
        diarized = await diarization.process_segment(segment)
        repo = self.require_repository()

        async with self._enrollment_lock:
            profile = self._find_voice_profile(diarization, diarized.voice_id)
            if profile is not None:
                # Re-sync speaker metadata in case a concurrent enroll_voice updated it.
                diarized = replace(
                    diarized,
                    speaker_name=profile.speaker_name,
                    is_enrolled=profile.is_enrolled,
                )

            record = await asyncio.to_thread(repo.add_diarized_segment, meeting_id, diarized)
            if profile is not None:
                await asyncio.to_thread(repo.upsert_voice, meeting_id, profile)
            self._active_segment_count += 1

        await self._ws_manager.broadcast(
            build_segment_event(
                record,
                sequence=diarized.sequence,
                is_new_voice=diarized.is_new_voice,
                is_enrolled=diarized.is_enrolled,
                degraded=diarized.degraded,
            )
        )

    async def _handle_voice_detected(
        self,
        meeting_id: int,
        diarization: Any,
        event: VoiceDetectedEvent,
    ) -> None:
        if self._repository is not None and self._database_available:
            profile = self._find_voice_profile(diarization, event.voice_id)
            if profile is not None:
                async with self._enrollment_lock:
                    try:
                        await asyncio.to_thread(
                            self._repository.upsert_voice,
                            meeting_id,
                            profile,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Failed to upsert newly detected voice '%s': %s",
                            event.voice_id,
                            sanitize_web_error(str(exc), self._settings),
                        )

        await self._ws_manager.broadcast(
            build_voice_detected_event(event, meeting_id=meeting_id)
        )

    async def _handle_diarization_status(self, event: DiarizationStatusEvent) -> None:
        self._diarization_status = event.status
        safe_msg = sanitize_web_error(event.message, self._settings)
        safe_hint = sanitize_web_error(event.hint, self._settings) if event.hint else None

        if event.status == "ready":
            await self._ws_manager.broadcast(
                build_status_event(
                    event="diarization_ready",
                    status=self.get_status(),
                    message=safe_msg,
                )
            )
            return

        if event.status == "degraded":
            await self._ws_manager.broadcast(
                build_status_event(
                    event="diarization_degraded",
                    status=self.get_status(),
                    message=safe_msg,
                )
            )
            await self._ws_manager.broadcast(
                build_error_event(
                    code=event.error_code or "diarization_degraded",
                    message=safe_msg,
                    hint=safe_hint,
                    state=self._state,
                    recoverable=True,
                )
            )
            return

        self._last_error = safe_msg
        await self._ws_manager.broadcast(
            build_error_event(
                code=event.error_code or "diarization_error",
                message=safe_msg,
                hint=safe_hint,
                state=self._state,
                recoverable=False,
            )
        )

    async def _handle_sink_change(
        self,
        old_sink: AudioSinkInfo,
        new_sink: AudioSinkInfo,
    ) -> None:
        self._current_sink = new_sink
        await self._ws_manager.broadcast(
            build_status_event(
                event="sink_changed",
                status=self.get_status(),
                message=(
                    f"Audio sink changed from '{old_sink.description}' "
                    f"to '{new_sink.description}'."
                ),
                previous_sink=SinkInfoResponse.from_sink_info(old_sink),
            )
        )

    async def enroll_voice(
        self,
        meeting_id: int,
        voice_id: str,
        name: str,
    ) -> VoiceEnrollmentResponse:
        """Enroll or rename a voice for an active or historical meeting."""
        repo = self.require_repository()
        cleaned_voice_id = voice_id.strip()
        cleaned_name = name.strip()
        if not cleaned_voice_id:
            raise ResourceNotFoundError("Voice identifier must not be empty.")

        async with self._enrollment_lock:
            active_meeting = self._active_meeting
            active_diarization = self._active_diarization
            is_active_meeting = (
                active_meeting is not None
                and active_meeting.id == meeting_id
                and active_diarization is not None
            )

            if is_active_meeting and active_diarization is not None:
                try:
                    event = await active_diarization.enroll_voice(
                        cleaned_voice_id,
                        cleaned_name,
                    )
                    previous_name = event.previous_name
                except VoiceNotFoundError:
                    previous_name = await self._lookup_persisted_voice_name(
                        repo,
                        meeting_id,
                        cleaned_voice_id,
                    )
            else:
                previous_name = await self._lookup_persisted_voice_name(
                    repo,
                    meeting_id,
                    cleaned_voice_id,
                )

            try:
                updated_segments = await asyncio.to_thread(
                    repo.rename_voice,
                    meeting_id,
                    cleaned_voice_id,
                    cleaned_name,
                )
            except MeetingNotFoundError as exc:
                raise ResourceNotFoundError(str(exc)) from exc

        await self._ws_manager.broadcast(
            build_voice_renamed_event(
                meeting_id=meeting_id,
                voice_id=cleaned_voice_id,
                previous_name=previous_name,
                new_name=cleaned_name,
                updated_count=updated_segments,
            )
        )

        return VoiceEnrollmentResponse(
            meeting_id=meeting_id,
            voice_id=cleaned_voice_id,
            previous_name=previous_name,
            display_name=cleaned_name,
            speaker_name=cleaned_name,
            is_enrolled=True,
            updated_segments=updated_segments,
        )

    @staticmethod
    async def _lookup_persisted_voice_name(
        repo: MeetingRepository,
        meeting_id: int,
        voice_id: str,
    ) -> str:
        try:
            voices = await asyncio.to_thread(repo.list_voices, meeting_id)
        except MeetingNotFoundError as exc:
            raise ResourceNotFoundError(str(exc)) from exc

        for voice in voices:
            if voice.voice_id == voice_id:
                return voice.speaker_name

        raise ResourceNotFoundError(
            f"Voice '{voice_id}' was not found for meeting id={meeting_id}."
        )

    async def shutdown(self) -> None:
        """Stop any active recording cleanly during server shutdown."""
        if self._state in (RecordingState.RECORDING, RecordingState.STOPPING):
            with contextlib.suppress(RecordingNotActiveError):
                await self.stop_recording()
