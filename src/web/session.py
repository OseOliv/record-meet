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

from audio.capture import (
    PipeWireAudioCapture,
    PipeWireSourceCapture,
    SinkSwitchCallback,
    SourceSwitchCallback,
)
from audio.models import AudioCaptureConfig, AudioChunk, AudioSinkInfo, AudioSourceInfo
from audio.wav_writer import DualStreamWavMixer
from config import Settings
from diarization.engine import PyannoteDiarizer
from diarization.models import (
    DiarizationConfig,
    DiarizationStatusEvent,
    DiarizedSegment,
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
    SourceInfoResponse,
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
SourceCaptureFactory = Callable[[AudioCaptureConfig, SourceSwitchCallback | None], Any]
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


def _default_source_capture_factory(
    config: AudioCaptureConfig,
    on_source_change: SourceSwitchCallback | None,
) -> PipeWireSourceCapture:
    return PipeWireSourceCapture(config, on_source_change=on_source_change)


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
        source_capture_factory: SourceCaptureFactory | None = None,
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
        self._source_capture_factory = source_capture_factory or _default_source_capture_factory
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
        self._session_segment_sequence: int = 0
        self._active_save_wav: bool = False
        self._active_wav_path: str | None = None
        self._active_capture_mic: bool = False
        self._mic_status: str = "disabled"
        self._active_capture: Any | None = None
        self._active_mic_capture: Any | None = None
        self._active_wav_mixer: DualStreamWavMixer | None = None
        self._active_transcriber: Any | None = None
        self._active_mic_transcriber: Any | None = None
        self._active_diarization: Any | None = None
        self._current_sink: AudioSinkInfo | None = None
        self._current_source: AudioSourceInfo | None = None
        self._started_at: datetime | None = None
        self._started_monotonic: float | None = None

        self._chunk_queue: asyncio.Queue[AudioChunk | None] | None = None
        self._mic_chunk_queue: asyncio.Queue[AudioChunk | None] | None = None
        self._producer_task: asyncio.Task[None] | None = None
        self._consumer_task: asyncio.Task[None] | None = None
        self._mic_producer_task: asyncio.Task[None] | None = None
        self._mic_consumer_task: asyncio.Task[None] | None = None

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
        source = (
            SourceInfoResponse.from_source_info(self._current_source)
            if self._current_source
            else None
        )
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
            capture_mic_default=self._settings.capture_mic,
            capture_mic=self._active_capture_mic,
            mic_status=self._mic_status,
            mic_speaker_name=self._settings.mic_speaker_name,
            active_meeting=self._active_meeting_summary(),
            started_at=self._started_at,
            elapsed_s=self._current_elapsed_s(),
            sink=sink,
            source=source,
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
        capture_mic: bool | None = None,
    ) -> RecordingActionResponse:
        """Start a new live recording session."""
        mic_unavailable_reason: str | None = None

        async with self._state_lock:
            if self._state in (RecordingState.RECORDING, RecordingState.STOPPING):
                raise RecordingConflictError("A recording session is already active.")

            repo = self.require_repository()
            self._last_error = None
            self._pipeline_error = None

            effective_save_wav = self._settings.save_wav if save_wav is None else save_wav
            effective_capture_mic = (
                self._settings.capture_mic if capture_mic is None else capture_mic
            )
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

            session_start_monotonic = time.monotonic()
            # When capture_mic is active and save_wav is enabled, DualStreamWavMixer owns the WAV.
            sink_wav_path = None if effective_capture_mic else wav_path
            audio_config = AudioCaptureConfig(wav_path=sink_wav_path)
            capture = self._capture_factory(audio_config, self._handle_sink_change)
            if effective_capture_mic and hasattr(capture, "set_session_start_monotonic"):
                capture.set_session_start_monotonic(session_start_monotonic)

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

            mic_capture: Any | None = None
            mic_status = "disabled"
            current_source: AudioSourceInfo | None = None
            wav_mixer: DualStreamWavMixer | None = None

            if effective_capture_mic:
                mic_audio_config = AudioCaptureConfig(wav_path=None)
                candidate_mic = self._source_capture_factory(
                    mic_audio_config,
                    self._handle_source_change,
                )
                if hasattr(candidate_mic, "set_session_start_monotonic"):
                    candidate_mic.set_session_start_monotonic(session_start_monotonic)
                try:
                    await candidate_mic.start()
                except asyncio.CancelledError:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(candidate_mic.stop())
                    with contextlib.suppress(Exception):
                        await asyncio.shield(capture.stop())
                    with contextlib.suppress(Exception):
                        await asyncio.shield(asyncio.to_thread(repo.delete_meeting, meeting.id))
                    self._state = RecordingState.IDLE
                    raise
                except Exception as exc:
                    with contextlib.suppress(Exception):
                        await candidate_mic.stop()
                    mic_status = "unavailable"
                    mic_unavailable_reason = sanitize_web_error(str(exc), self._settings)
                    logger.warning(
                        "Microphone capture unavailable at startup; continuing with sink only: %s",
                        mic_unavailable_reason,
                    )
                else:
                    mic_capture = candidate_mic
                    mic_status = "active"
                    current_source = getattr(mic_capture, "current_source", None)

                if effective_save_wav and wav_path is not None:
                    try:
                        wav_mixer = DualStreamWavMixer(
                            wav_path,
                            sample_rate=audio_config.sample_rate,
                            channels=audio_config.channels,
                            sample_width=audio_config.sample_width,
                        )
                        if mic_capture is None:
                            wav_mixer.mark_stream_ended("source")
                    except Exception as exc:
                        if mic_capture is not None:
                            with contextlib.suppress(Exception):
                                await mic_capture.stop()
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
            mic_queue: asyncio.Queue[AudioChunk | None] | None = None
            mic_transcriber: Any | None = None

            self._active_meeting = meeting
            self._active_segment_count = 0
            self._session_segment_sequence = 0
            self._active_save_wav = effective_save_wav
            self._active_wav_path = wav_path_str
            self._active_capture_mic = effective_capture_mic
            self._mic_status = mic_status
            self._active_capture = capture
            self._active_mic_capture = mic_capture
            self._active_wav_mixer = wav_mixer
            self._active_transcriber = transcriber
            self._active_diarization = diarization
            self._current_sink = getattr(capture, "current_sink", None)
            self._current_source = current_source
            self._started_at = datetime.now(UTC)
            self._started_monotonic = session_start_monotonic
            self._chunk_queue = queue
            self._diarization_status = "loading"
            self._state = RecordingState.RECORDING

            self._producer_task = asyncio.create_task(
                self._producer_loop(capture, queue, wav_mixer=wav_mixer),
                name=f"record-meet-producer-{meeting.id}",
            )
            self._consumer_task = asyncio.create_task(
                self._consumer_loop(meeting.id, queue, transcriber, diarization),
                name=f"record-meet-consumer-{meeting.id}",
            )

            if mic_capture is not None:
                mic_queue = asyncio.Queue(maxsize=self._queue_maxsize)
                mic_transcriber = self._transcriber_factory(
                    self._transcription_config,
                    self._whisper_transcriber,
                )
                self._mic_chunk_queue = mic_queue
                self._active_mic_transcriber = mic_transcriber
                self._mic_producer_task = asyncio.create_task(
                    self._mic_producer_loop(mic_capture, mic_queue, wav_mixer=wav_mixer),
                    name=f"record-meet-mic-producer-{meeting.id}",
                )
                self._mic_consumer_task = asyncio.create_task(
                    self._mic_consumer_loop(meeting.id, mic_queue, mic_transcriber),
                    name=f"record-meet-mic-consumer-{meeting.id}",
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
        if mic_unavailable_reason is not None:
            await self._ws_manager.broadcast(
                build_error_event(
                    code="mic_unavailable",
                    message=(
                        "Microfone indisponível; gravando apenas o áudio do sistema. "
                        f"({mic_unavailable_reason})"
                    ),
                    hint="Verifique se há um microfone padrão ativo no PipeWire.",
                    state=RecordingState.RECORDING,
                    recoverable=True,
                )
            )
            await self._ws_manager.broadcast(
                build_status_event(
                    event="source_unavailable",
                    status=status,
                    message=f"Microfone indisponível: {mic_unavailable_reason}",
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
                mic_capture = self._active_mic_capture
                wav_mixer = self._active_wav_mixer
                producer_task = self._producer_task
                consumer_task = self._consumer_task
                mic_producer_task = self._mic_producer_task
                mic_consumer_task = self._mic_consumer_task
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

            if mic_capture is not None:
                try:
                    await mic_capture.stop()
                except Exception as exc:
                    safe_msg = sanitize_web_error(str(exc), self._settings)
                    logger.warning("Error while stopping microphone capture: %s", safe_msg)

            for label, task in (
                ("Producer", producer_task),
                ("Microphone producer", mic_producer_task),
                ("Consumer", consumer_task),
                ("Microphone consumer", mic_consumer_task),
            ):
                if task is not None:
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:
                        safe_msg = sanitize_web_error(str(exc), self._settings)
                        logger.warning("%s task terminated with error: %s", label, safe_msg)
                        if label in ("Producer", "Consumer"):
                            self._pipeline_error = self._pipeline_error or safe_msg
                            self._last_error = self._last_error or safe_msg

            if wav_mixer is not None and not wav_mixer.is_closed:
                try:
                    await asyncio.to_thread(wav_mixer.close)
                except Exception as exc:
                    safe_msg = sanitize_web_error(str(exc), self._settings)
                    logger.warning("Error while closing DualStreamWavMixer: %s", safe_msg)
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
                all_tasks = (
                    producer_task,
                    consumer_task,
                    mic_producer_task,
                    mic_consumer_task,
                )
                for task in all_tasks:
                    if task is not None and not task.done():
                        task.cancel()
                if capture is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(capture.stop())
                if mic_capture is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.shield(mic_capture.stop())
                for task in all_tasks:
                    if task is not None and not task.done():
                        with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
                            await asyncio.wait_for(task, timeout=2.0)
                if wav_mixer is not None and not wav_mixer.is_closed:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(wav_mixer.close)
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
        self._session_segment_sequence = 0
        self._active_save_wav = False
        self._active_wav_path = None
        self._active_capture_mic = False
        self._mic_status = "disabled"
        self._active_capture = None
        self._active_mic_capture = None
        self._active_wav_mixer = None
        self._active_transcriber = None
        self._active_mic_transcriber = None
        self._active_diarization = None
        self._current_sink = None
        self._current_source = None
        self._started_at = None
        self._started_monotonic = None
        self._chunk_queue = None
        self._mic_chunk_queue = None
        self._producer_task = None
        self._consumer_task = None
        self._mic_producer_task = None
        self._mic_consumer_task = None

    async def _abort_active_session_on_error(
        self,
        *,
        code: str,
        message: str,
        caller_task: asyncio.Task[Any] | None,
    ) -> None:
        """Stop captures, cancel sibling pipeline tasks and transition to ERROR on fatal error."""
        async with self._state_lock:
            self._pipeline_error = self._pipeline_error or message
            self._last_error = message
            if self._state != RecordingState.RECORDING:
                # stop_recording() or a sibling task already owns teardown.
                already_owned = True
                capture = None
                mic_capture = None
                wav_mixer = None
                siblings: tuple[asyncio.Task[None] | None, ...] = ()
                save_wav = self._active_save_wav
                wav_path = self._active_wav_path
            else:
                already_owned = False
                self._state = RecordingState.STOPPING
                capture = self._active_capture
                mic_capture = self._active_mic_capture
                wav_mixer = self._active_wav_mixer
                save_wav = self._active_save_wav
                wav_path = self._active_wav_path
                siblings = tuple(
                    task
                    for task in (
                        self._producer_task,
                        self._consumer_task,
                        self._mic_producer_task,
                        self._mic_consumer_task,
                    )
                    if task is not None and task is not caller_task
                )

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
            if mic_capture is not None:
                with contextlib.suppress(Exception):
                    await mic_capture.stop()
            for sibling in siblings:
                if sibling is not None and not sibling.done():
                    sibling.cancel()
            for sibling in siblings:
                if sibling is not None and not sibling.done():
                    with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
                        await asyncio.wait_for(sibling, timeout=2.0)
            if wav_mixer is not None and not wav_mixer.is_closed:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(wav_mixer.close)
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
        *,
        wav_mixer: DualStreamWavMixer | None = None,
    ) -> None:
        try:
            async for chunk in capture.chunks():
                if wav_mixer is not None and not wav_mixer.is_closed:
                    await asyncio.to_thread(
                        wav_mixer.write,
                        "sink",
                        chunk.pcm_s16le,
                        channels=chunk.channels,
                    )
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
            if wav_mixer is not None and not wav_mixer.is_closed:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(wav_mixer.mark_stream_ended, "sink")
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(None)

    async def _mic_producer_loop(
        self,
        mic_capture: Any,
        queue: asyncio.Queue[AudioChunk | None],
        *,
        wav_mixer: DualStreamWavMixer | None = None,
    ) -> None:
        try:
            async for chunk in mic_capture.chunks():
                if wav_mixer is not None and not wav_mixer.is_closed:
                    await asyncio.to_thread(
                        wav_mixer.write,
                        "source",
                        chunk.pcm_s16le,
                        channels=chunk.channels,
                    )
                if queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                    logger.warning(
                        "Microphone chunk queue full (%d); dropped oldest chunk to avoid blocking.",
                        queue.maxsize,
                    )
                queue.put_nowait(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            safe_msg = sanitize_web_error(str(exc), self._settings)
            logger.warning("Microphone capture producer failed: %s", safe_msg)
            await self._handle_mic_runtime_failure(
                safe_msg,
                caller_task=asyncio.current_task(),
            )
        finally:
            if wav_mixer is not None and not wav_mixer.is_closed:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(wav_mixer.mark_stream_ended, "source")
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(None)

    async def _mic_consumer_loop(
        self,
        meeting_id: int,
        queue: asyncio.Queue[AudioChunk | None],
        transcriber: Any,
    ) -> None:
        try:
            await transcriber.load()

            while True:
                item = await queue.get()
                if item is None:
                    break
                segments = await transcriber.process_chunk(item)
                for seg in segments:
                    await self._process_mic_transcribed_segment(meeting_id, seg)

            flushed = await transcriber.flush()
            for seg in flushed:
                await self._process_mic_transcribed_segment(meeting_id, seg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            safe_msg = sanitize_web_error(str(exc), self._settings)
            logger.warning("Microphone transcription consumer failed: %s", safe_msg)
            await self._handle_mic_runtime_failure(
                safe_msg,
                caller_task=asyncio.current_task(),
            )

    async def _handle_mic_runtime_failure(
        self,
        message: str,
        *,
        caller_task: asyncio.Task[Any] | None,
    ) -> None:
        """Tear down only the microphone stream on runtime failure without stopping sink capture."""
        async with self._state_lock:
            if self._state != RecordingState.RECORDING or self._mic_status != "active":
                return
            mic_capture = self._active_mic_capture
            wav_mixer = self._active_wav_mixer
            mic_producer = self._mic_producer_task
            self._active_mic_capture = None
            self._current_source = None
            self._mic_status = "unavailable"
            save_wav = self._active_save_wav
            wav_path = self._active_wav_path

        if mic_capture is not None:
            with contextlib.suppress(Exception):
                await mic_capture.stop()

        if wav_mixer is not None and not wav_mixer.is_closed:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(wav_mixer.mark_stream_ended, "source")

        if (
            caller_task is not mic_producer
            and mic_producer is not None
            and not mic_producer.done()
        ):
            mic_producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
                await asyncio.wait_for(mic_producer, timeout=2.0)

        await self._ws_manager.broadcast(
            build_error_event(
                code="mic_capture_error",
                message=(
                    "Captura do microfone interrompida; gravação do áudio do sistema continua "
                    f"ativa. ({message})"
                ),
                hint="Verifique o microfone conectado no PipeWire.",
                state=self._state,
                recoverable=True,
            )
        )
        await self._ws_manager.broadcast(
            build_status_event(
                event="source_unavailable",
                status=self.get_status(),
                message=f"Microfone indisponível: {message}",
                save_wav=save_wav,
                wav_path=wav_path,
            )
        )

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
    def _resolve_voice_id(diarization: Any, voice_id: str | None) -> str | None:
        if diarization is None or not voice_id:
            return voice_id
        resolver = getattr(diarization, "resolve_voice_id", None)
        if callable(resolver):
            return resolver(voice_id)
        return voice_id

    @staticmethod
    def _find_voice_profile(diarization: Any, voice_id: str | None) -> VoiceProfile | None:
        if diarization is None or not voice_id:
            return None
        for profile in getattr(diarization, "voices", ()):
            if profile.voice_id == voice_id:
                return profile
        return None

    async def _persist_and_broadcast_segment(
        self,
        meeting_id: int,
        diarized: DiarizedSegment,
        *,
        diarization: Any | None = None,
    ) -> None:
        repo = self.require_repository()

        async with self._enrollment_lock:
            resolved_voice_id = self._resolve_voice_id(diarization, diarized.voice_id)
            if resolved_voice_id != diarized.voice_id:
                diarized = replace(
                    diarized,
                    voice_id=resolved_voice_id,
                    is_new_voice=False,
                )

            profile = self._find_voice_profile(diarization, diarized.voice_id)
            if profile is not None:
                # Re-sync speaker metadata in case a concurrent enroll_voice renamed or merged it.
                diarized = replace(
                    diarized,
                    voice_id=profile.voice_id,
                    speaker_name=profile.speaker_name,
                    is_enrolled=profile.is_enrolled,
                )

            sequence = self._session_segment_sequence
            self._session_segment_sequence += 1
            diarized = replace(diarized, sequence=sequence)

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

    async def _process_transcribed_segment(
        self,
        meeting_id: int,
        diarization: Any,
        segment: TranscribedSegment,
    ) -> None:
        diarized = await diarization.process_segment(segment)
        await self._persist_and_broadcast_segment(
            meeting_id,
            diarized,
            diarization=diarization,
        )

    async def _process_mic_transcribed_segment(
        self,
        meeting_id: int,
        segment: TranscribedSegment,
    ) -> None:
        diarized = DiarizedSegment.from_transcribed_segment(
            segment,
            voice_id=None,
            speaker_name=self._settings.mic_speaker_name,
            is_new_voice=False,
            is_enrolled=True,
            degraded=False,
        )
        await self._persist_and_broadcast_segment(meeting_id, diarized)

    async def _handle_voice_detected(
        self,
        meeting_id: int,
        diarization: Any,
        event: VoiceDetectedEvent,
    ) -> None:
        was_merged = False
        async with self._enrollment_lock:
            resolved_voice_id = self._resolve_voice_id(diarization, event.voice_id)
            if resolved_voice_id != event.voice_id:
                was_merged = True
            profile = self._find_voice_profile(diarization, resolved_voice_id)
            if self._repository is not None and self._database_available and profile is not None:
                try:
                    await asyncio.to_thread(
                        self._repository.upsert_voice,
                        meeting_id,
                        profile,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to upsert newly detected voice '%s': %s",
                        profile.voice_id,
                        sanitize_web_error(str(exc), self._settings),
                    )

        if not was_merged:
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

    async def _handle_source_change(
        self,
        old_source: AudioSourceInfo,
        new_source: AudioSourceInfo,
    ) -> None:
        self._current_source = new_source
        await self._ws_manager.broadcast(
            build_status_event(
                event="source_changed",
                status=self.get_status(),
                message=(
                    f"Microphone changed from '{old_source.description}' "
                    f"to '{new_source.description}'."
                ),
                previous_source=SourceInfoResponse.from_source_info(old_source),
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

            in_memory_event = None
            merged_profile: VoiceProfile | None = None
            previous_name: str | None = None
            if is_active_meeting and active_diarization is not None:
                try:
                    in_memory_event = await active_diarization.enroll_voice(
                        cleaned_voice_id,
                        cleaned_name,
                    )
                    previous_name = in_memory_event.previous_name
                    if getattr(in_memory_event, "is_merged", False):
                        merged_profile = self._find_voice_profile(
                            active_diarization,
                            in_memory_event.voice_id,
                        )
                except VoiceNotFoundError:
                    previous_name = None

            if previous_name is None:
                previous_name = await self._lookup_persisted_voice_name(
                    repo,
                    meeting_id,
                    cleaned_voice_id,
                )

            rename_or_merge = getattr(repo, "rename_or_merge_voice", None)
            if callable(rename_or_merge):
                try:
                    rename_result = await asyncio.to_thread(
                        rename_or_merge,
                        meeting_id,
                        cleaned_voice_id,
                        cleaned_name,
                        merged_profile=merged_profile,
                    )
                except MeetingNotFoundError as exc:
                    raise ResourceNotFoundError(str(exc)) from exc

                effective_voice_id = rename_result.voice.voice_id
                effective_name = rename_result.voice.speaker_name
                resolved_previous_name = previous_name or rename_result.previous_name
                updated_segments = rename_result.updated_segments
                is_merged = rename_result.merged
                merged_from = rename_result.merged_from_voice_id
                merged_into = rename_result.merged_into_voice_id
                target_voice_resp = (
                    VoiceResponse.from_voice_record(rename_result.voice) if is_merged else None
                )
            else:
                try:
                    updated_segments = await asyncio.to_thread(
                        repo.rename_voice,
                        meeting_id,
                        cleaned_voice_id,
                        cleaned_name,
                    )
                except MeetingNotFoundError as exc:
                    raise ResourceNotFoundError(str(exc)) from exc

                is_merged = bool(in_memory_event and getattr(in_memory_event, "is_merged", False))
                effective_voice_id = (
                    in_memory_event.voice_id
                    if is_merged and in_memory_event is not None
                    else cleaned_voice_id
                )
                effective_name = (
                    in_memory_event.new_name
                    if is_merged and in_memory_event is not None
                    else cleaned_name
                )
                resolved_previous_name = previous_name
                merged_from = (
                    in_memory_event.merged_from_voice_id
                    if is_merged and in_memory_event is not None
                    else None
                )
                merged_into = (
                    in_memory_event.merged_into_voice_id
                    if is_merged and in_memory_event is not None
                    else None
                )
                target_voice_resp = (
                    VoiceResponse.from_voice_profile(merged_profile)
                    if is_merged and merged_profile is not None
                    else None
                )

        await self._ws_manager.broadcast(
            build_voice_renamed_event(
                meeting_id=meeting_id,
                voice_id=effective_voice_id,
                previous_name=resolved_previous_name,
                new_name=effective_name,
                updated_count=updated_segments,
                merged=is_merged,
                merged_from_voice_id=merged_from,
                merged_into_voice_id=merged_into,
                target_voice=target_voice_resp,
            )
        )

        return VoiceEnrollmentResponse(
            meeting_id=meeting_id,
            voice_id=effective_voice_id,
            previous_name=resolved_previous_name,
            display_name=effective_name,
            speaker_name=effective_name,
            is_enrolled=True,
            updated_segments=updated_segments,
            merged=is_merged,
            merged_from_voice_id=merged_from,
            merged_into_voice_id=merged_into,
            target_voice=target_voice_resp,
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
