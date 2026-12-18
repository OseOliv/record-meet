"""Deterministic unit tests for RecordingSessionManager orchestration."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from audio.models import (
    AudioCaptureConfig,
    AudioChunk,
    AudioSinkInfo,
    AudioSourceInfo,
    DefaultSourceNotFoundError,
    PipeWireError,
    PipeWireUnavailableError,
)
from config import Settings
from diarization.models import (
    DiarizationConfig,
    DiarizationDeviceResolution,
    DiarizedSegment,
    MissingHFTokenError,
    VoiceProfile,
)
from diarization.session import SpeakerDiarizationSession
from storage.models import (
    MeetingNotFoundError,
    MeetingRecord,
    SegmentRecord,
    VoiceRecord,
    VoiceRenameResult,
)
from storage.repository import _combine_centroids
from transcription.models import DeviceResolution, TranscribedSegment
from web.schemas import (
    RecordingConflictError,
    RecordingNotActiveError,
    RecordingState,
    ResourceNotFoundError,
    ServiceUnavailableError,
)
from web.session import RecordingSessionManager
from web.ws import WebSocketManager


class InMemoryMeetingRepository:
    """Thread-safe in-memory double implementing the MeetingRepository contract."""

    def __init__(self) -> None:
        self._next_meeting_id = 1
        self._next_segment_id = 1
        self._next_voice_row_id = 1
        self.meetings: dict[int, MeetingRecord] = {}
        self.segments: dict[int, list[SegmentRecord]] = {}
        self.voices: dict[int, dict[str, VoiceRecord]] = {}

    def create_meeting(
        self,
        *,
        titulo: str | None = None,
        data: datetime | None = None,
        wav_path: str | None = None,
    ) -> MeetingRecord:
        mid = self._next_meeting_id
        self._next_meeting_id += 1
        meeting_date = data or datetime.now(UTC)
        cleaned = (titulo or "").strip() or f"Reunião {meeting_date.strftime('%Y-%m-%d %H:%M')}"
        record = MeetingRecord(
            id=mid,
            data=meeting_date,
            titulo=cleaned,
            wav_path=wav_path,
            segments=(),
            voices=(),
            segment_count=0,
        )
        self.meetings[mid] = record
        self.segments[mid] = []
        self.voices[mid] = {}
        return record

    def delete_meeting(self, meeting_id: int) -> bool:
        existed = meeting_id in self.meetings
        self.meetings.pop(meeting_id, None)
        self.segments.pop(meeting_id, None)
        self.voices.pop(meeting_id, None)
        return existed

    def add_diarized_segment(self, meeting_id: int, segment: DiarizedSegment) -> SegmentRecord:
        if meeting_id not in self.meetings:
            raise MeetingNotFoundError(f"Meeting with id={meeting_id} was not found.")
        sid = self._next_segment_id
        self._next_segment_id += 1
        record = SegmentRecord(
            id=sid,
            meeting_id=meeting_id,
            t_ini=segment.t_ini,
            t_fim=segment.t_fim,
            voice_id=segment.voice_id,
            t_falante=segment.t_falante,
            texto=segment.texto,
        )
        self.segments[meeting_id].append(record)
        return record

    def upsert_voice(self, meeting_id: int, profile: VoiceProfile) -> VoiceRecord:
        if meeting_id not in self.meetings:
            raise MeetingNotFoundError(f"Meeting with id={meeting_id} was not found.")
        existing = self.voices[meeting_id].get(profile.voice_id)
        row_id = existing.id if existing else self._next_voice_row_id
        if existing is None:
            self._next_voice_row_id += 1
        display_name = profile.display_name or (existing.display_name if existing else None)
        record = VoiceRecord(
            id=row_id,
            meeting_id=meeting_id,
            voice_id=profile.voice_id,
            display_name=display_name,
            centroid=tuple(float(x) for x in profile.centroid.tolist()),
            sample_count=profile.sample_count,
            total_speech_s=float(profile.total_speech_s),
        )
        self.voices[meeting_id][profile.voice_id] = record
        return record

    def rename_or_merge_voice(
        self,
        meeting_id: int,
        voice_id: str,
        new_name: str,
        *,
        merged_profile: VoiceProfile | None = None,
    ) -> VoiceRenameResult:
        if meeting_id not in self.meetings:
            raise MeetingNotFoundError(f"Meeting with id={meeting_id} was not found.")
        cleaned_voice_id = voice_id.strip()
        cleaned_name = new_name.strip()
        target_key = cleaned_name.casefold()

        ordered = sorted(self.voices[meeting_id].values(), key=lambda v: v.id)
        source = self.voices[meeting_id].get(cleaned_voice_id)
        previous_name = source.speaker_name if source is not None else cleaned_voice_id
        target = next(
            (
                v
                for v in ordered
                if v.voice_id != cleaned_voice_id
                and (v.display_name or v.voice_id).strip().casefold() == target_key
            ),
            None,
        )

        if target is not None:
            target_name = target.display_name or cleaned_name
            if merged_profile is not None:
                centroid: tuple[float, ...] | None = tuple(
                    float(x) for x in merged_profile.centroid.tolist()
                )
                sample_count = merged_profile.sample_count
                total_speech_s = float(merged_profile.total_speech_s)
            elif source is not None:
                t_w = (
                    float(target.total_speech_s)
                    if target.total_speech_s > 0.0
                    else float(max(target.sample_count, 1))
                )
                s_w = (
                    float(source.total_speech_s)
                    if source.total_speech_s > 0.0
                    else float(max(source.sample_count, 1))
                )
                combined = _combine_centroids(target.centroid, t_w, source.centroid, s_w)
                centroid = tuple(combined) if combined is not None else None
                sample_count = target.sample_count + source.sample_count
                total_speech_s = float(target.total_speech_s) + float(source.total_speech_s)
            else:
                centroid = target.centroid
                sample_count = target.sample_count
                total_speech_s = target.total_speech_s

            merged_record = VoiceRecord(
                id=target.id,
                meeting_id=meeting_id,
                voice_id=target.voice_id,
                display_name=target_name,
                centroid=centroid,
                sample_count=sample_count,
                total_speech_s=total_speech_s,
            )
            self.voices[meeting_id][target.voice_id] = merged_record
            self.voices[meeting_id].pop(cleaned_voice_id, None)

            updated = 0
            new_segments: list[SegmentRecord] = []
            for seg in self.segments[meeting_id]:
                if seg.voice_id == cleaned_voice_id or (
                    seg.voice_id is None and seg.t_falante == cleaned_voice_id
                ):
                    new_segments.append(
                        SegmentRecord(
                            id=seg.id,
                            meeting_id=seg.meeting_id,
                            t_ini=seg.t_ini,
                            t_fim=seg.t_fim,
                            voice_id=target.voice_id,
                            t_falante=target_name,
                            texto=seg.texto,
                        )
                    )
                    updated += 1
                elif seg.voice_id == target.voice_id and seg.t_falante != target_name:
                    new_segments.append(
                        SegmentRecord(
                            id=seg.id,
                            meeting_id=seg.meeting_id,
                            t_ini=seg.t_ini,
                            t_fim=seg.t_fim,
                            voice_id=target.voice_id,
                            t_falante=target_name,
                            texto=seg.texto,
                        )
                    )
                    updated += 1
                else:
                    new_segments.append(seg)
            self.segments[meeting_id] = new_segments
            return VoiceRenameResult(
                meeting_id=meeting_id,
                voice=merged_record,
                previous_name=previous_name,
                updated_segments=updated,
                merged=True,
                merged_from_voice_id=cleaned_voice_id,
                merged_into_voice_id=target.voice_id,
            )

        row_id = source.id if source else self._next_voice_row_id
        if source is None:
            self._next_voice_row_id += 1
        updated_record = VoiceRecord(
            id=row_id,
            meeting_id=meeting_id,
            voice_id=cleaned_voice_id,
            display_name=cleaned_name,
            centroid=source.centroid if source else None,
            sample_count=source.sample_count if source else 1,
            total_speech_s=source.total_speech_s if source else 0.0,
        )
        self.voices[meeting_id][cleaned_voice_id] = updated_record
        updated = 0
        new_segments = []
        for seg in self.segments[meeting_id]:
            if seg.voice_id == cleaned_voice_id or (
                seg.voice_id is None and seg.t_falante == cleaned_voice_id
            ):
                new_segments.append(
                    SegmentRecord(
                        id=seg.id,
                        meeting_id=seg.meeting_id,
                        t_ini=seg.t_ini,
                        t_fim=seg.t_fim,
                        voice_id=cleaned_voice_id,
                        t_falante=cleaned_name,
                        texto=seg.texto,
                    )
                )
                updated += 1
            else:
                new_segments.append(seg)
        self.segments[meeting_id] = new_segments
        return VoiceRenameResult(
            meeting_id=meeting_id,
            voice=updated_record,
            previous_name=previous_name,
            updated_segments=updated,
            merged=False,
        )

    def rename_voice(self, meeting_id: int, voice_id: str, new_name: str) -> int:
        return self.rename_or_merge_voice(meeting_id, voice_id, new_name).updated_segments

    def list_voices(self, meeting_id: int) -> list[VoiceRecord]:
        if meeting_id not in self.meetings:
            raise MeetingNotFoundError(f"Meeting with id={meeting_id} was not found.")
        return sorted(self.voices[meeting_id].values(), key=lambda v: v.id)

    def get_meeting(
        self,
        meeting_id: int,
        *,
        include_segments: bool = True,
        include_voices: bool = False,
    ) -> MeetingRecord | None:
        base = self.meetings.get(meeting_id)
        if base is None:
            return None
        segs = tuple(self.segments[meeting_id]) if include_segments else ()
        voices = tuple(self.list_voices(meeting_id)) if include_voices else ()
        return MeetingRecord(
            id=base.id,
            data=base.data,
            titulo=base.titulo,
            wav_path=base.wav_path,
            segments=segs,
            voices=voices,
            segment_count=len(self.segments[meeting_id]),
        )

    def list_meetings(
        self,
        *,
        include_segments: bool = True,
        include_voices: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[MeetingRecord]:
        ordered = sorted(
            self.meetings.values(),
            key=lambda m: (m.data, m.id),
            reverse=True,
        )
        sliced = ordered[offset : (offset + limit) if limit is not None else None]
        return [
            self.get_meeting(
                m.id,
                include_segments=include_segments,
                include_voices=include_voices,
            )  # type: ignore[misc]
            for m in sliced
        ]


class _FakeCapture:
    def __init__(
        self,
        config: AudioCaptureConfig,
        on_sink_change: Any = None,
        *,
        chunks_to_emit: list[AudioChunk] | None = None,
        start_error: Exception | None = None,
        wait_for_stop: bool = True,
    ) -> None:
        self.config = config
        self.on_sink_change = on_sink_change
        self._chunks = list(chunks_to_emit or [])
        self._start_error = start_error
        self._wait_for_stop = wait_for_stop
        self._stop_event = asyncio.Event()
        self.started = False
        self.stopped = False
        self.current_sink = AudioSinkInfo(
            node_id=10,
            serial="10",
            node_name="alsa_output.default",
            description="Built-in Speakers",
        )

    async def start(self) -> None:
        if self._start_error is not None:
            raise self._start_error
        self.started = True

    async def stop(self) -> None:
        self.stopped = True
        self._stop_event.set()

    async def trigger_sink_change(self, new_sink: AudioSinkInfo) -> None:
        old = self.current_sink
        self.current_sink = new_sink
        if self.on_sink_change is not None:
            res = self.on_sink_change(old, new_sink)
            if asyncio.iscoroutine(res):
                await res

    async def chunks(self) -> AsyncIterator[AudioChunk]:
        for chunk in self._chunks:
            if self._stop_event.is_set():
                break
            yield chunk
            await asyncio.sleep(0)
        if self._wait_for_stop:
            await self._stop_event.wait()


class _FakeStreamingTranscriber:
    def __init__(
        self,
        *,
        resolution: DeviceResolution | None = None,
        flush_segments: list[TranscribedSegment] | None = None,
    ) -> None:
        self._resolution = resolution or DeviceResolution(
            requested_device="cpu",
            active_device="cpu",
            model_name="small",
            compute_type="int8",
        )
        self._flush_segments = list(flush_segments or [])
        self._seq = 0
        self.flushed = False

    async def load(self) -> DeviceResolution:
        return self._resolution

    async def process_chunk(self, chunk: AudioChunk) -> list[TranscribedSegment]:
        seg = TranscribedSegment(
            sequence=self._seq,
            t_ini=chunk.timestamp_s,
            t_fim=chunk.timestamp_s + max(chunk.duration_s, 2.0),
            text=f"Fala {self._seq}",
            audio=np.ones(1600, dtype=np.float32) * (self._seq + 1),
        )
        self._seq += 1
        return [seg]

    async def flush(self) -> list[TranscribedSegment]:
        self.flushed = True
        return list(self._flush_segments)


class _FakeDiarizer:
    def __init__(
        self,
        config: DiarizationConfig,
        *,
        fail_load: Exception | None = None,
    ) -> None:
        self.config = config
        self._fail_load = fail_load
        self._loaded = False
        self._resolution: DiarizationDeviceResolution | None = None
        self._counter = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device_resolution(self) -> DiarizationDeviceResolution | None:
        return self._resolution

    def load(self) -> DiarizationDeviceResolution:
        if self._fail_load is not None:
            raise self._fail_load
        self._loaded = True
        self._resolution = DiarizationDeviceResolution(
            requested_device=self.config.device,
            active_device=self.config.device,
            pipeline_model=self.config.pipeline_model,
        )
        return self._resolution

    def extract_embedding(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        self._counter += 1
        if self._counter == 1:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)


class _RecordingWSManager(WebSocketManager):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []

    async def broadcast(self, payload: dict[str, Any]) -> int:
        self.events.append(payload)
        return await super().broadcast(payload)


def _make_chunk(seq: int, ts: float = 0.0) -> AudioChunk:
    return AudioChunk(
        pcm_s16le=b"\x00\x00" * 1600,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        sequence=seq,
        timestamp_s=ts,
        duration_s=1.0,
        sink_name="alsa_output.default",
    )


def test_full_recording_lifecycle_flushes_buffer_and_emits_ws_events(tmp_path: Path) -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu", data_dir=tmp_path, save_wav=False)
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()
        created_captures: list[_FakeCapture] = []

        flush_seg = TranscribedSegment(
            sequence=99,
            t_ini=2.0,
            t_fim=3.5,
            text="Trecho final drenado no stop.",
            audio=np.ones(1600, dtype=np.float32),
        )
        fake_transcriber = _FakeStreamingTranscriber(
            resolution=DeviceResolution(
                requested_device="cuda",
                active_device="cpu",
                model_name="small",
                compute_type="int8",
                fell_back_to_cpu=True,
                fallback_reason="CUDA unavailable",
            ),
            flush_segments=[flush_seg],
        )

        def capture_factory(cfg: AudioCaptureConfig, on_sink_change: Any) -> _FakeCapture:
            cap = _FakeCapture(
                cfg,
                on_sink_change,
                chunks_to_emit=[_make_chunk(0, 0.0)],
            )
            created_captures.append(cap)
            return cap

        def diarization_factory(
            cfg: DiarizationConfig,
            _diarizer: Any,
            on_voice_detected: Any,
            on_status: Any,
        ) -> SpeakerDiarizationSession:
            return SpeakerDiarizationSession(
                cfg,
                diarizer=_FakeDiarizer(cfg),
                on_voice_detected=on_voice_detected,
                on_status=on_status,
            )

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=capture_factory,
            transcriber_factory=lambda _c, _w: fake_transcriber,
            diarization_session_factory=diarization_factory,
        )

        started = await manager.start_recording(titulo="Sprint Planning", save_wav=True)
        assert started.status.state == RecordingState.RECORDING
        assert started.meeting.titulo == "Sprint Planning"
        assert started.meeting.wav_path is not None
        assert started.meeting.wav_path.endswith(".wav")
        assert created_captures[0].config.wav_path is not None

        # Wait for the first chunk to be processed and persisted.
        for _ in range(50):
            if len(repo.segments[started.meeting.id]) >= 1:
                break
            await asyncio.sleep(0.01)

        # Trigger sink change while recording.
        new_sink = AudioSinkInfo(
            node_id=22,
            serial="22",
            node_name="bluez_output.headset",
            description="Bluetooth Headset",
        )
        await created_captures[0].trigger_sink_change(new_sink)
        assert manager.get_status().sink is not None
        assert manager.get_status().sink.node_name == "bluez_output.headset"

        # Enroll detected voice while recording is active.
        enrolled = await manager.enroll_voice(started.meeting.id, "Voz 1", "Maria")
        assert enrolled.speaker_name == "Maria"
        assert enrolled.updated_segments == 1

        stopped = await manager.stop_recording()
        assert stopped.status.state == RecordingState.IDLE
        assert fake_transcriber.flushed is True
        assert created_captures[0].stopped is True
        assert stopped.meeting.segment_count == 2

        persisted = repo.get_meeting(started.meeting.id, include_segments=True, include_voices=True)
        assert persisted is not None
        assert len(persisted.segments) == 2
        assert persisted.segments[0].t_falante == "Maria"
        assert persisted.segments[1].texto == "Trecho final drenado no stop."

        event_types = [e["type"] for e in ws.events]
        assert "status" in event_types
        assert "voice_detected" in event_types
        assert "segment" in event_types
        assert "voice_renamed" in event_types

        status_events = [e["event"] for e in ws.events if e["type"] == "status"]
        assert "recording_started" in status_events
        assert "device_resolved" in status_events
        assert "diarization_ready" in status_events
        assert "sink_changed" in status_events
        assert "recording_stopping" in status_events
        assert "recording_stopped" in status_events

        assert manager.get_status().fell_back_to_cpu is True
        assert manager.get_status().device == "cpu"

    asyncio.run(_run())


def test_save_wav_false_override_disables_wav_even_when_setting_is_true(tmp_path: Path) -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu", data_dir=tmp_path, save_wav=True)
        repo = InMemoryMeetingRepository()
        seen_configs: list[AudioCaptureConfig] = []

        def capture_factory(cfg: AudioCaptureConfig, on_sink_change: Any) -> _FakeCapture:
            seen_configs.append(cfg)
            return _FakeCapture(cfg, on_sink_change)

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            capture_factory=capture_factory,
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        res = await manager.start_recording(save_wav=False)
        assert seen_configs[0].wav_path is None
        assert res.meeting.wav_path is None
        await manager.stop_recording()

    asyncio.run(_run())


def test_conflict_on_double_start_and_error_on_idle_stop() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            capture_factory=lambda cfg, cb: _FakeCapture(cfg, cb),
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        with pytest.raises(RecordingNotActiveError):
            await manager.stop_recording()

        await manager.start_recording()
        with pytest.raises(RecordingConflictError):
            await manager.start_recording()

        await manager.stop_recording()

    asyncio.run(_run())


def test_pipewire_failure_cleans_up_orphan_meeting_and_redacts_secrets() -> None:
    async def _run() -> None:
        settings = Settings(
            _env_file=None,
            device="cpu",
            database_url="postgresql://user:supersecretpass@localhost:5432/record_meet",
            hf_token="hf_super_secret_token_999",
        )
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()

        def failing_capture(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
            return _FakeCapture(
                cfg,
                cb,
                start_error=PipeWireUnavailableError(
                    "pw-record failed with hf_super_secret_token_999 and "
                    "postgresql://user:supersecretpass@localhost:5432/record_meet"
                ),
            )

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=failing_capture,
        )

        with pytest.raises(ServiceUnavailableError) as exc_info:
            await manager.start_recording(titulo="Orphan")

        assert "supersecretpass" not in str(exc_info.value)
        assert "hf_super_secret_token_999" not in str(exc_info.value)
        assert len(repo.meetings) == 0
        assert manager.state == RecordingState.ERROR
        assert manager.get_status().last_error is not None
        assert "supersecretpass" not in manager.get_status().last_error

        error_events = [e for e in ws.events if e["type"] == "error"]
        assert len(error_events) == 1
        assert error_events[0]["code"] == "audio_capture_failed"
        assert "supersecretpass" not in error_events[0]["message"]
        assert "hf_super_secret_token_999" not in error_events[0]["message"]

    asyncio.run(_run())


def test_degraded_diarization_without_hf_token_emits_recoverable_error_and_continues() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu", hf_token=None)
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()

        def degraded_diarization(
            cfg: DiarizationConfig,
            _diarizer: Any,
            on_voice_detected: Any,
            on_status: Any,
        ) -> SpeakerDiarizationSession:
            return SpeakerDiarizationSession(
                cfg,
                diarizer=_FakeDiarizer(
                    cfg,
                    fail_load=MissingHFTokenError("HF_TOKEN is not set."),
                ),
                on_voice_detected=on_voice_detected,
                on_status=on_status,
            )

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=lambda cfg, cb: _FakeCapture(
                cfg,
                cb,
                chunks_to_emit=[_make_chunk(0, 0.0)],
            ),
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=degraded_diarization,
        )

        started = await manager.start_recording()
        for _ in range(50):
            if len(repo.segments[started.meeting.id]) >= 1:
                break
            await asyncio.sleep(0.01)

        await manager.stop_recording()

        assert manager.get_status().diarization_status == "degraded"
        assert len(repo.segments[started.meeting.id]) == 1
        assert repo.segments[started.meeting.id][0].t_falante == "Desconhecido"

        error_events = [e for e in ws.events if e["type"] == "error"]
        assert any(
            e["code"] == "missing_hf_token" and e["recoverable"] is True for e in error_events
        )
        segment_events = [e for e in ws.events if e["type"] == "segment"]
        assert len(segment_events) == 1
        assert segment_events[0]["degraded"] is True

    asyncio.run(_run())


def test_enroll_voice_historical_meeting_and_missing_resources() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()
        meeting = repo.create_meeting(titulo="Retro")
        repo.upsert_voice(
            meeting.id,
            VoiceProfile(voice_id="Voz 1", centroid=np.array([1.0, 0.0], dtype=np.float32)),
        )
        repo.add_diarized_segment(
            meeting.id,
            DiarizedSegment(
                sequence=0,
                t_ini=1.0,
                t_fim=2.0,
                text="Olá",
                voice_id="Voz 1",
                speaker_name="Voz 1",
            ),
        )

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
        )

        renamed = await manager.enroll_voice(meeting.id, "Voz 1", "Carlos")
        assert renamed.meeting_id == meeting.id
        assert renamed.previous_name == "Voz 1"
        assert renamed.speaker_name == "Carlos"
        assert renamed.updated_segments == 1
        assert any(e["type"] == "voice_renamed" and e["new_name"] == "Carlos" for e in ws.events)

        with pytest.raises(ResourceNotFoundError):
            await manager.enroll_voice(meeting.id, "Voz 99", "Alguem")

        with pytest.raises(ResourceNotFoundError):
            await manager.enroll_voice(999, "Voz 1", "Alguem")

    asyncio.run(_run())


def test_consumer_fatal_error_aborts_capture_stops_producer_and_allows_restart() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()
        captures: list[_FakeCapture] = []
        fail_first_run = True

        class _FailingLoadTranscriber(_FakeStreamingTranscriber):
            async def load(self) -> DeviceResolution:
                raise RuntimeError("Whisper model load failed")

        def capture_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
            cap = _FakeCapture(cfg, cb, chunks_to_emit=[_make_chunk(0, 0.0)], wait_for_stop=True)
            captures.append(cap)
            return cap

        def transcriber_factory(_c: Any, _w: Any) -> _FakeStreamingTranscriber:
            nonlocal fail_first_run
            if fail_first_run:
                fail_first_run = False
                return _FailingLoadTranscriber()
            return _FakeStreamingTranscriber()

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=capture_factory,
            transcriber_factory=transcriber_factory,
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        await manager.start_recording(titulo="Crash Consumer")
        producer_task = manager._producer_task
        assert producer_task is not None

        for _ in range(50):
            if manager.state == RecordingState.ERROR:
                break
            await asyncio.sleep(0.01)

        assert manager.state == RecordingState.ERROR
        assert captures[0].stopped is True
        assert producer_task.done() is True
        assert manager.get_status().active_meeting is None
        assert any(
            e["type"] == "error"
            and e["code"] == "pipeline_error"
            and e["state"] == "error"
            and e["recoverable"] is False
            for e in ws.events
        )

        # Starting a new session after fatal consumer error must succeed without 409.
        restarted = await manager.start_recording(titulo="Recovered Session")
        assert restarted.status.state == RecordingState.RECORDING
        await manager.stop_recording()
        assert manager.state == RecordingState.IDLE

    asyncio.run(_run())


def test_producer_fatal_error_aborts_session_and_allows_restart() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()
        captures: list[_FakeCapture] = []
        fail_first_run = True

        class _FailingStreamCapture(_FakeCapture):
            async def chunks(self) -> AsyncIterator[AudioChunk]:
                yield _make_chunk(0, 0.0)
                raise PipeWireError("pw-record exited unexpectedly")

        def capture_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
            nonlocal fail_first_run
            if fail_first_run:
                fail_first_run = False
                cap: _FakeCapture = _FailingStreamCapture(cfg, cb)
            else:
                cap = _FakeCapture(cfg, cb)
            captures.append(cap)
            return cap

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=capture_factory,
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        await manager.start_recording(titulo="Crash Producer")

        for _ in range(50):
            if manager.state == RecordingState.ERROR:
                break
            await asyncio.sleep(0.01)

        assert manager.state == RecordingState.ERROR
        assert captures[0].stopped is True
        assert manager.get_status().active_meeting is None
        assert any(
            e["type"] == "error"
            and e["code"] == "audio_capture_error"
            and e["state"] == "error"
            and e["recoverable"] is False
            for e in ws.events
        )

        restarted = await manager.start_recording(titulo="After Producer Crash")
        assert restarted.status.state == RecordingState.RECORDING
        await manager.stop_recording()
        assert manager.state == RecordingState.IDLE

    asyncio.run(_run())


def test_cancelled_stop_recording_cleans_up_and_recovers_from_error_state() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        stop_entered = asyncio.Event()
        captures: list[_FakeCapture] = []

        class _SlowStopCapture(_FakeCapture):
            async def stop(self) -> None:
                stop_entered.set()
                await asyncio.sleep(0.05)
                await super().stop()

        def capture_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
            cap = _SlowStopCapture(cfg, cb) if not captures else _FakeCapture(cfg, cb)
            captures.append(cap)
            return cap

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            capture_factory=capture_factory,
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        await manager.start_recording(titulo="Cancel Stop")
        producer_task = manager._producer_task
        consumer_task = manager._consumer_task
        assert producer_task is not None
        assert consumer_task is not None

        stop_task = asyncio.create_task(manager.stop_recording())
        await stop_entered.wait()
        stop_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await stop_task

        assert manager.state == RecordingState.ERROR
        assert manager.get_status().active_meeting is None
        assert captures[0].stopped is True
        assert producer_task.done() is True
        assert consumer_task.done() is True

        # Must be able to start a fresh session instead of being stuck in STOPPING.
        restarted = await manager.start_recording(titulo="Recovered After Cancel")
        assert restarted.status.state == RecordingState.RECORDING
        await manager.stop_recording()
        assert manager.state == RecordingState.IDLE

    asyncio.run(_run())


def test_concurrent_stop_recording_shares_stop_future() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        stop_started = asyncio.Event()
        release_stop = asyncio.Event()

        class _GatedStopCapture(_FakeCapture):
            async def stop(self) -> None:
                stop_started.set()
                await release_stop.wait()
                await super().stop()

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            capture_factory=lambda cfg, cb: _GatedStopCapture(cfg, cb),
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        started = await manager.start_recording(titulo="Concurrent Stop")
        first_stop = asyncio.create_task(manager.stop_recording())
        await stop_started.wait()
        second_stop = asyncio.create_task(manager.stop_recording())
        await asyncio.sleep(0)
        release_stop.set()

        res1, res2 = await asyncio.gather(first_stop, second_stop)
        assert res1.meeting.id == started.meeting.id
        assert res2.meeting.id == started.meeting.id
        assert res1.status.state == RecordingState.IDLE
        assert res2.status.state == RecordingState.IDLE

    asyncio.run(_run())


def test_full_queue_drops_oldest_chunk_without_deadlock() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        release_consumer = asyncio.Event()
        processed_sequences: list[int] = []

        class _BlockedTranscriber(_FakeStreamingTranscriber):
            async def load(self) -> DeviceResolution:
                await release_consumer.wait()
                return await super().load()

            async def process_chunk(self, chunk: AudioChunk) -> list[TranscribedSegment]:
                processed_sequences.append(chunk.sequence)
                return await super().process_chunk(chunk)

        chunks = [_make_chunk(i, float(i)) for i in range(6)]
        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            capture_factory=lambda cfg, cb: _FakeCapture(
                cfg,
                cb,
                chunks_to_emit=chunks,
                wait_for_stop=True,
            ),
            transcriber_factory=lambda _c, _w: _BlockedTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
            queue_maxsize=2,
        )

        await manager.start_recording(titulo="Queue Overflow")
        # Let producer push all 6 chunks while consumer is blocked on load().
        await asyncio.sleep(0.05)
        release_consumer.set()

        stopped = await manager.stop_recording()
        assert stopped.status.state == RecordingState.IDLE
        # Queue size was 2, so older chunks were dropped and the latest ones were kept.
        assert len(processed_sequences) <= 2
        assert 5 in processed_sequences

    asyncio.run(_run())


def test_cancelled_capture_start_rolls_back_orphan_meeting() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        start_entered = asyncio.Event()
        created: list[_FakeCapture] = []

        class _HangingStartCapture(_FakeCapture):
            async def start(self) -> None:
                start_entered.set()
                await asyncio.sleep(10.0)

        def capture_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
            cap = _HangingStartCapture(cfg, cb)
            created.append(cap)
            return cap

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            capture_factory=capture_factory,
        )

        start_task = asyncio.create_task(manager.start_recording(titulo="Cancelled Start"))
        await start_entered.wait()
        start_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await start_task

        assert created[0].stopped is True
        assert len(repo.meetings) == 0
        assert manager.state == RecordingState.IDLE

    asyncio.run(_run())


class _FakeSourceCapture:
    def __init__(
        self,
        config: AudioCaptureConfig,
        on_source_change: Any = None,
        *,
        chunks_to_emit: list[AudioChunk] | None = None,
        start_error: Exception | None = None,
        stream_error: Exception | None = None,
        wait_for_stop: bool = False,
        source: AudioSourceInfo | None = None,
    ) -> None:
        self.config = config
        self.on_source_change = on_source_change
        self._chunks = list(chunks_to_emit or [])
        self._start_error = start_error
        self._stream_error = stream_error
        self._wait_for_stop = wait_for_stop
        self.current_source = source or AudioSourceInfo(
            node_id=20,
            serial="200",
            node_name="alsa_input.usb-mic",
            description="USB Mic",
        )
        self.started = False
        self.stopped = False
        self.session_start_monotonic: float | None = None
        self._stop_event = asyncio.Event()

    def set_session_start_monotonic(self, value: float | None) -> None:
        self.session_start_monotonic = value

    async def start(self) -> None:
        if self._start_error is not None:
            raise self._start_error
        self.started = True

    async def stop(self) -> None:
        self.stopped = True
        self._stop_event.set()

    async def chunks(self) -> AsyncIterator[AudioChunk]:
        for chunk in self._chunks:
            if self._stop_event.is_set():
                break
            yield chunk
        if self._stream_error is not None:
            raise self._stream_error
        if self._wait_for_stop:
            await self._stop_event.wait()


def test_dual_stream_mic_capture_unifies_chronologically_and_mixes_wav(tmp_path: Path) -> None:
    import wave

    async def _run() -> None:
        settings = Settings(
            _env_file=None,
            device="cpu",
            data_dir=tmp_path,
            mic_speaker_name="Você",
        )
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()

        sink_pcm = np.array([[1000, 1000]] * 160, dtype="<i2").tobytes()
        mic_pcm = np.array([[500, 500]] * 160, dtype="<i2").tobytes()
        sink_chunk = AudioChunk(
            pcm_s16le=sink_pcm,
            sample_rate=48000,
            channels=2,
            sample_width=2,
            sequence=0,
            timestamp_s=2.0,
            duration_s=0.2,
            sink_name="alsa_output.default",
            source_kind="sink",
        )
        mic_chunk = AudioChunk(
            pcm_s16le=mic_pcm,
            sample_rate=48000,
            channels=2,
            sample_width=2,
            sequence=0,
            timestamp_s=1.0,
            duration_s=0.2,
            sink_name="alsa_input.usb-mic",
            source_kind="source",
        )

        created_mic: list[_FakeSourceCapture] = []

        def source_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeSourceCapture:
            cap = _FakeSourceCapture(cfg, cb, chunks_to_emit=[mic_chunk], wait_for_stop=True)
            created_mic.append(cap)
            return cap

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=lambda cfg, cb: _FakeCapture(
                cfg,
                cb,
                chunks_to_emit=[sink_chunk],
                wait_for_stop=True,
            ),
            source_capture_factory=source_factory,
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        started = await manager.start_recording(
            titulo="Reunião Dual",
            save_wav=True,
            capture_mic=True,
        )
        assert started.status.capture_mic is True
        assert started.status.mic_status == "active"
        assert started.status.source is not None
        assert started.status.source.node_name == "alsa_input.usb-mic"
        assert created_mic[0].session_start_monotonic is not None

        # Simulate hot-swap of microphone in runtime.
        new_mic = AudioSourceInfo(
            node_id=21,
            serial="201",
            node_name="bluez_input.headset",
            description="Headset Mic",
        )
        await created_mic[0].on_source_change(created_mic[0].current_source, new_mic)
        assert manager.get_status().source is not None
        assert manager.get_status().source.node_name == "bluez_input.headset"

        await asyncio.sleep(0.05)
        stopped = await manager.stop_recording()
        assert stopped.status.state == RecordingState.IDLE
        assert created_mic[0].stopped is True

        # Check chronological ordering and speaker labels in repository.
        meeting = repo.get_meeting(started.meeting.id, include_segments=True, include_voices=True)
        assert meeting is not None
        assert [seg.t_ini for seg in meeting.segments] == [1.0, 2.0]
        assert meeting.segments[0].t_falante == "Você"
        assert meeting.segments[0].voice_id is None
        assert meeting.segments[1].voice_id == "Voz 1"
        # Microphone must not pollute diarized voices list.
        assert [v.voice_id for v in meeting.voices] == ["Voz 1"]

        # Check WS events (source_changed + unique monotonic segment sequences).
        assert any(
            e["type"] == "status"
            and e["event"] == "source_changed"
            and e["previous_source"]["node_name"] == "alsa_input.usb-mic"
            and e["source"]["node_name"] == "bluez_input.headset"
            for e in ws.events
        )
        seg_events = [e for e in ws.events if e["type"] == "segment"]
        assert len(seg_events) == 2
        assert len({e["sequence"] for e in seg_events}) == 2

        # Check mixed WAV file has summed samples (1000 + 500 = 1500).
        assert meeting.wav_path is not None
        with wave.open(meeting.wav_path, "rb") as reader:
            assert reader.getnchannels() == 2
            assert reader.getnframes() == 160
            samples = np.frombuffer(reader.readframes(160), dtype="<i2").reshape(-1, 2)
            np.testing.assert_array_equal(samples, np.full((160, 2), 1500, dtype="<i2"))

    asyncio.run(_run())


def test_mic_unavailable_at_start_falls_back_to_sink_with_recoverable_warning(
    tmp_path: Path,
) -> None:
    import wave

    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu", data_dir=tmp_path)
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()

        sink_chunk = AudioChunk(
            pcm_s16le=np.array([[800, 800]] * 80, dtype="<i2").tobytes(),
            sample_rate=48000,
            channels=2,
            sample_width=2,
            sequence=0,
            timestamp_s=0.5,
            duration_s=0.2,
            sink_name="alsa_output.default",
        )

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=lambda cfg, cb: _FakeCapture(
                cfg, cb, chunks_to_emit=[sink_chunk], wait_for_stop=True
            ),
            source_capture_factory=lambda cfg, cb: _FakeSourceCapture(
                cfg,
                cb,
                start_error=DefaultSourceNotFoundError("No default Audio/Source"),
            ),
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        started = await manager.start_recording(
            titulo="Sem Mic",
            save_wav=True,
            capture_mic=True,
        )
        assert started.status.state == RecordingState.RECORDING
        assert started.status.capture_mic is True
        assert started.status.mic_status == "unavailable"
        assert started.status.source is None

        await asyncio.sleep(0.05)
        stopped = await manager.stop_recording()
        assert stopped.status.state == RecordingState.IDLE
        assert len(repo.segments[started.meeting.id]) == 1

        assert any(
            e["type"] == "error"
            and e["code"] == "mic_unavailable"
            and e["recoverable"] is True
            and e["state"] == "recording"
            for e in ws.events
        )
        assert any(
            e["type"] == "status" and e["event"] == "source_unavailable" for e in ws.events
        )

        assert stopped.meeting.wav_path is not None
        with wave.open(stopped.meeting.wav_path, "rb") as reader:
            assert reader.getnframes() == 80

    asyncio.run(_run())


def test_mic_runtime_failure_keeps_sink_recording_and_fatal_sink_stops_both() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()
        created_mic: list[_FakeSourceCapture] = []

        def failing_mic_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeSourceCapture:
            cap = _FakeSourceCapture(
                cfg,
                cb,
                stream_error=PipeWireError("mic disconnected"),
            )
            created_mic.append(cap)
            return cap

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=lambda cfg, cb: _FakeCapture(
                cfg, cb, chunks_to_emit=[_make_chunk(0, 0.0)], wait_for_stop=True
            ),
            source_capture_factory=failing_mic_factory,
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )

        started = await manager.start_recording(titulo="Mic Drop", capture_mic=True)
        for _ in range(50):
            if manager.get_status().mic_status == "unavailable":
                break
            await asyncio.sleep(0.01)

        assert manager.state == RecordingState.RECORDING
        assert manager.get_status().mic_status == "unavailable"
        assert manager.get_status().source is None
        assert created_mic[0].stopped is True
        assert any(
            e["type"] == "error" and e["code"] == "mic_capture_error" and e["recoverable"] is True
            for e in ws.events
        )

        await manager.stop_recording()
        assert len(repo.segments[started.meeting.id]) == 1

        # Fatal sink error must tear down BOTH sink and mic cleanly.
        sink_caps: list[_FakeCapture] = []
        mic_caps: list[_FakeSourceCapture] = []

        class _FailingSinkCapture(_FakeCapture):
            async def chunks(self) -> AsyncIterator[AudioChunk]:
                yield _make_chunk(0, 0.0)
                raise PipeWireError("sink died")

        def sink_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
            cap = _FailingSinkCapture(cfg, cb)
            sink_caps.append(cap)
            return cap

        def ok_mic_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeSourceCapture:
            cap = _FakeSourceCapture(cfg, cb, wait_for_stop=True)
            mic_caps.append(cap)
            return cap

        manager2 = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            capture_factory=sink_factory,
            source_capture_factory=ok_mic_factory,
            transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
            ),
        )
        await manager2.start_recording(titulo="Fatal Sink", capture_mic=True)
        for _ in range(50):
            if manager2.state == RecordingState.ERROR:
                break
            await asyncio.sleep(0.01)

        assert manager2.state == RecordingState.ERROR
        assert sink_caps[0].stopped is True
        assert mic_caps[0].stopped is True

    asyncio.run(_run())


def test_enroll_voice_merges_duplicate_name_and_blocks_resurrection() -> None:
    async def _run() -> None:
        settings = Settings(_env_file=None, device="cpu")
        repo = InMemoryMeetingRepository()
        ws = _RecordingWSManager()

        class _TwoSpeakerDiarizer(_FakeDiarizer):
            def __init__(self, config: DiarizationConfig) -> None:
                super().__init__(config)
                self._vectors = [
                    np.array([1.0, 0.0, 0.0], dtype=np.float32),
                    np.array([0.0, 1.0, 0.0], dtype=np.float32),
                ]
                self._idx = 0

            def extract_embedding(
                self,
                audio: np.ndarray,
                sample_rate: int = 16000,
            ) -> np.ndarray | None:
                vec = self._vectors[min(self._idx, len(self._vectors) - 1)]
                self._idx += 1
                return vec

        class _LongTwoSpeakerTranscriber(_FakeStreamingTranscriber):
            async def process_chunk(self, chunk: AudioChunk) -> list[TranscribedSegment]:
                return [
                    TranscribedSegment(
                        sequence=chunk.sequence,
                        t_ini=chunk.timestamp_s,
                        t_fim=chunk.timestamp_s + 3.5,
                        text=f"Fala {chunk.sequence}",
                        audio=np.full(16000, 0.2, dtype=np.float32),
                        sample_rate=16000,
                    )
                ]

        manager = RecordingSessionManager(
            settings,
            repository=repo,  # type: ignore[arg-type]
            ws_manager=ws,
            capture_factory=lambda cfg, cb: _FakeCapture(
                cfg,
                cb,
                chunks_to_emit=[_make_chunk(0, 0.0), _make_chunk(1, 4.0)],
                wait_for_stop=True,
            ),
            transcriber_factory=lambda _c, _w: _LongTwoSpeakerTranscriber(),
            diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
                c,
                diarizer=_TwoSpeakerDiarizer(c),
                on_voice_detected=vd,
                on_status=st,
            ),
        )

        started = await manager.start_recording(titulo="Merge Live")
        meeting_id = started.meeting.id
        for _ in range(50):
            if len(repo.segments[meeting_id]) >= 2:
                break
            await asyncio.sleep(0.01)

        assert len(repo.list_voices(meeting_id)) == 2
        first_rename = await manager.enroll_voice(meeting_id, "Voz 1", "Ana")
        assert first_rename.merged is False
        assert first_rename.voice_id == "Voz 1"

        # Renaming Voz 2 to "  ana  " merges into Voz 1 (case-insensitive + trimmed)
        merged_resp = await manager.enroll_voice(meeting_id, "Voz 2", "  ana  ")
        assert merged_resp.merged is True
        assert merged_resp.voice_id == "Voz 1"
        assert merged_resp.speaker_name == "Ana"
        assert merged_resp.merged_from_voice_id == "Voz 2"
        assert merged_resp.merged_into_voice_id == "Voz 1"
        assert merged_resp.target_voice is not None
        assert merged_resp.target_voice.voice_id == "Voz 1"
        assert merged_resp.target_voice.sample_count == 2
        assert [v.voice_id for v in repo.list_voices(meeting_id)] == ["Voz 1"]
        assert all(
            s.voice_id == "Voz 1" and s.t_falante == "Ana" for s in repo.segments[meeting_id]
        )

        # Late rename targeting already-merged Voz 2 must return 404 (ResourceNotFoundError),
        # keep Voz 1 as "Ana", and NEVER resurrect Voz 2 in memory or repository
        with pytest.raises(ResourceNotFoundError):
            await manager.enroll_voice(meeting_id, "Voz 2", "Carlos")

        assert [v.voice_id for v in repo.list_voices(meeting_id)] == ["Voz 1"]
        assert repo.list_voices(meeting_id)[0].speaker_name == "Ana"
        diarization_ref = manager._active_diarization
        assert diarization_ref is not None
        assert [v.voice_id for v in diarization_ref.voices] == ["Voz 1"]
        assert diarization_ref.voices[0].speaker_name == "Ana"

        # In-flight segment carrying stale "Voz 2" (even with is_new_voice=True) must NOT
        # resurrect Voz 2 in repository and must clear is_new_voice in the WS broadcast
        stale_segment = DiarizedSegment(
            sequence=99,
            t_ini=8.0,
            t_fim=10.0,
            text="Em voo",
            voice_id="Voz 2",
            speaker_name="Voz 2",
            is_new_voice=True,
            is_enrolled=False,
        )
        await manager._persist_and_broadcast_segment(
            meeting_id,
            stale_segment,
            diarization=diarization_ref,
        )
        assert [v.voice_id for v in repo.list_voices(meeting_id)] == ["Voz 1"]
        assert repo.segments[meeting_id][-1].voice_id == "Voz 1"
        assert repo.segments[meeting_id][-1].t_falante == "Ana"
        ws_segments = [ev for ev in ws.events if ev.get("type") == "segment"]
        assert ws_segments[-1]["voice_id"] == "Voz 1"
        assert ws_segments[-1]["is_new_voice"] is False

        await manager.stop_recording()

        # Historical meeting merge (without active diarization session)
        hist = repo.create_meeting(titulo="Histórica")
        repo.upsert_voice(
            hist.id,
            VoiceProfile(
                voice_id="Voz 1",
                display_name="Carlos",
                centroid=np.array([1.0, 0.0], dtype=np.float32),
                sample_count=2,
                total_speech_s=4.0,
            ),
        )
        repo.upsert_voice(
            hist.id,
            VoiceProfile(
                voice_id="Voz 2",
                display_name=None,
                centroid=np.array([0.0, 1.0], dtype=np.float32),
                sample_count=1,
                total_speech_s=2.0,
            ),
        )
        repo.add_diarized_segment(
            hist.id,
            DiarizedSegment(
                sequence=0,
                t_ini=0.0,
                t_fim=2.0,
                text="A",
                voice_id="Voz 1",
                speaker_name="Carlos",
            ),
        )
        repo.add_diarized_segment(
            hist.id,
            DiarizedSegment(
                sequence=1,
                t_ini=3.0,
                t_fim=5.0,
                text="B",
                voice_id="Voz 2",
                speaker_name="Voz 2",
            ),
        )

        hist_merge = await manager.enroll_voice(hist.id, "Voz 2", "CARLOS")
        assert hist_merge.merged is True
        assert hist_merge.voice_id == "Voz 1"
        assert hist_merge.speaker_name == "Carlos"
        assert hist_merge.merged_from_voice_id == "Voz 2"
        assert hist_merge.merged_into_voice_id == "Voz 1"
        assert hist_merge.target_voice is not None
        assert hist_merge.target_voice.sample_count == 3
        assert hist_merge.target_voice.total_speech_s == pytest.approx(6.0)
        assert [v.voice_id for v in repo.list_voices(hist.id)] == ["Voz 1"]
        assert all(
            s.voice_id == "Voz 1" and s.t_falante == "Carlos" for s in repo.segments[hist.id]
        )

    asyncio.run(_run())
