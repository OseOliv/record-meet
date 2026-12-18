"""WebSocket connection manager and structured real-time event payload builders."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from fastapi import WebSocket

from diarization.models import VoiceDetectedEvent
from storage.models import SegmentRecord
from transcription.models import format_timestamp_mmss
from web.schemas import (
    RecordingState,
    SinkInfoResponse,
    SourceInfoResponse,
    StatusResponse,
    VoiceResponse,
)

logger = logging.getLogger(__name__)


class WebSocketManager:
    """Manages active WebSocket clients and fault-isolated JSON broadcasts."""

    def __init__(self, *, send_timeout_s: float = 5.0) -> None:
        if send_timeout_s <= 0:
            raise ValueError(f"send_timeout_s must be positive, got {send_timeout_s}")
        self._send_timeout_s = send_timeout_s
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        """Return the number of currently connected WebSocket clients."""
        return len(self._connections)

    async def connect(self, websocket: WebSocket) -> None:
        """Accept an incoming WebSocket connection and register it."""
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        """Remove a WebSocket connection from the active set (idempotent)."""
        async with self._lock:
            self._connections.discard(websocket)

    async def send_json(self, websocket: WebSocket, payload: dict[str, Any]) -> bool:
        """Send a JSON payload to one client with a bounded timeout.

        Returns True on success; disconnects and returns False on timeout or send error.
        """
        try:
            await asyncio.wait_for(websocket.send_json(payload), timeout=self._send_timeout_s)
            return True
        except Exception as exc:
            logger.debug("Removing WebSocket client after send failure: %s", exc)
            await self.disconnect(websocket)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    websocket.close(),
                    timeout=min(self._send_timeout_s, 1.0),
                )
            return False

    async def broadcast(self, payload: dict[str, Any]) -> int:
        """Broadcast a JSON payload to all active clients, pruning failed ones."""
        async with self._lock:
            snapshot = tuple(self._connections)
        if not snapshot:
            return 0

        results = await asyncio.gather(
            *(self.send_json(ws, payload) for ws in snapshot),
            return_exceptions=True,
        )
        return sum(1 for item in results if item is True)

    async def close_all(
        self,
        *,
        code: int = 1001,
        reason: str = "Server shutting down",
    ) -> None:
        """Gracefully close all connected WebSocket clients."""
        async with self._lock:
            snapshot = tuple(self._connections)
            self._connections.clear()

        async def _close_one(ws: WebSocket) -> None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    ws.close(code=code, reason=reason),
                    timeout=min(self._send_timeout_s, 2.0),
                )

        if snapshot:
            await asyncio.gather(*(_close_one(ws) for ws in snapshot), return_exceptions=True)


def build_segment_event(
    record: SegmentRecord,
    *,
    sequence: int,
    is_new_voice: bool = False,
    is_enrolled: bool = False,
    degraded: bool = False,
) -> dict[str, Any]:
    """Build a ``segment`` WebSocket event payload from a persisted ``SegmentRecord``."""
    return {
        "type": "segment",
        "id": record.id,
        "meeting_id": record.meeting_id,
        "sequence": sequence,
        "t_ini": record.t_ini,
        "t_fim": record.t_fim,
        "mm_ss": record.mm_ss,
        "formatted_timestamp": record.formatted_timestamp,
        "voice_id": record.voice_id,
        "speaker_name": record.speaker_name,
        "t_falante": record.t_falante,
        "texto": record.texto,
        "text": record.text,
        "is_new_voice": is_new_voice,
        "is_enrolled": is_enrolled,
        "degraded": degraded,
    }


def build_voice_detected_event(
    event: VoiceDetectedEvent,
    *,
    meeting_id: int,
) -> dict[str, Any]:
    """Build a ``voice_detected`` WebSocket event payload."""
    return {
        "type": "voice_detected",
        "meeting_id": meeting_id,
        "voice_id": event.voice_id,
        "speaker_name": event.speaker_name,
        "segment_sequence": event.segment_sequence,
        "t_ini": event.t_ini,
        "t_fim": event.t_fim,
        "mm_ss": format_timestamp_mmss(event.t_ini),
        "sample_count": event.sample_count,
        "is_enrolled": event.is_enrolled,
    }


def build_voice_renamed_event(
    *,
    meeting_id: int,
    voice_id: str,
    previous_name: str,
    new_name: str,
    updated_count: int,
    merged: bool = False,
    merged_from_voice_id: str | None = None,
    merged_into_voice_id: str | None = None,
    target_voice: VoiceResponse | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``voice_renamed`` WebSocket event payload."""
    payload: dict[str, Any] = {
        "type": "voice_renamed",
        "meeting_id": meeting_id,
        "voice_id": voice_id,
        "previous_name": previous_name,
        "new_name": new_name,
        "speaker_name": new_name,
        "updated_count": updated_count,
    }
    if merged:
        payload["merged"] = True
        payload["merged_from_voice_id"] = merged_from_voice_id
        payload["merged_into_voice_id"] = merged_into_voice_id
        if isinstance(target_voice, VoiceResponse):
            payload["target_voice"] = target_voice.model_dump()
        elif target_voice is not None:
            payload["target_voice"] = dict(target_voice)
    return payload


def build_status_event(
    *,
    event: str,
    status: StatusResponse,
    message: str = "",
    save_wav: bool | None = None,
    wav_path: str | None = None,
    previous_sink: SinkInfoResponse | None = None,
    previous_source: SourceInfoResponse | None = None,
    include_voices: bool = False,
) -> dict[str, Any]:
    """Build a ``status`` WebSocket event payload."""
    active = status.active_meeting
    resolved_wav_path = wav_path if wav_path is not None else (active.wav_path if active else None)
    resolved_save_wav = save_wav if save_wav is not None else bool(resolved_wav_path)

    payload: dict[str, Any] = {
        "type": "status",
        "event": event,
        "message": message,
        "state": status.state.value,
        "device": status.device,
        "requested_device": status.requested_device,
        "fell_back_to_cpu": status.fell_back_to_cpu,
        "whisper_model": status.whisper_model,
        "diarization_status": status.diarization_status,
        "meeting_id": active.id if active is not None else None,
        "meeting_title": active.titulo if active is not None else None,
        "started_at": status.started_at.isoformat() if status.started_at is not None else None,
        "elapsed_s": status.elapsed_s,
        "save_wav": resolved_save_wav,
        "wav_path": resolved_wav_path,
        "capture_mic": status.capture_mic,
        "mic_status": status.mic_status,
        "sink": status.sink.model_dump() if status.sink is not None else None,
        "source": status.source.model_dump() if status.source is not None else None,
    }
    if previous_sink is not None:
        payload["previous_sink"] = previous_sink.model_dump()
    if previous_source is not None:
        payload["previous_source"] = previous_source.model_dump()
    if include_voices or event == "snapshot":
        payload["voices"] = [voice.model_dump() for voice in status.voices]
    return payload


def build_error_event(
    *,
    code: str,
    message: str,
    hint: str | None = None,
    state: RecordingState | str = RecordingState.ERROR,
    recoverable: bool = False,
) -> dict[str, Any]:
    """Build an ``error`` WebSocket event payload."""
    state_value = state.value if isinstance(state, RecordingState) else str(state)
    return {
        "type": "error",
        "code": code,
        "message": message,
        "hint": hint,
        "state": state_value,
        "recoverable": recoverable,
    }
