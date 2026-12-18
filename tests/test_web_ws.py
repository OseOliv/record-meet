"""Unit tests for WebSocketManager and structured WebSocket event builders."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

from audio.models import AudioSinkInfo
from diarization.models import VoiceDetectedEvent
from storage.models import SegmentRecord
from web.schemas import (
    MeetingSummaryResponse,
    RecordingState,
    SinkInfoResponse,
    StatusResponse,
    VoiceResponse,
)
from web.ws import (
    WebSocketManager,
    build_error_event,
    build_segment_event,
    build_status_event,
    build_voice_detected_event,
    build_voice_renamed_event,
)


class _FakeWebSocket:
    def __init__(
        self,
        *,
        fail_send: bool = False,
        send_delay_s: float = 0.0,
    ) -> None:
        self.accepted = False
        self.closed = False
        self.close_code: int | None = None
        self.sent: list[dict[str, Any]] = []
        self._fail_send = fail_send
        self._send_delay_s = send_delay_s

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self._send_delay_s > 0:
            await asyncio.sleep(self._send_delay_s)
        if self._fail_send:
            raise RuntimeError("socket closed")
        self.sent.append(payload)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_code = code


def test_websocket_manager_connect_broadcast_and_disconnect() -> None:
    async def _run() -> None:
        manager = WebSocketManager(send_timeout_s=1.0)
        ws1 = _FakeWebSocket()
        ws2 = _FakeWebSocket()

        await manager.connect(ws1)  # type: ignore[arg-type]
        await manager.connect(ws2)  # type: ignore[arg-type]
        assert ws1.accepted is True
        assert ws2.accepted is True
        assert manager.active_count == 2

        delivered = await manager.broadcast({"type": "ping"})
        assert delivered == 2
        assert ws1.sent == [{"type": "ping"}]
        assert ws2.sent == [{"type": "ping"}]

        await manager.disconnect(ws1)  # type: ignore[arg-type]
        await manager.disconnect(ws1)  # type: ignore[arg-type]
        assert manager.active_count == 1

    asyncio.run(_run())


def test_websocket_manager_prunes_broken_and_slow_clients_without_blocking_others() -> None:
    async def _run() -> None:
        manager = WebSocketManager(send_timeout_s=0.05)
        healthy = _FakeWebSocket()
        broken = _FakeWebSocket(fail_send=True)
        slow = _FakeWebSocket(send_delay_s=0.5)

        await manager.connect(healthy)  # type: ignore[arg-type]
        await manager.connect(broken)  # type: ignore[arg-type]
        await manager.connect(slow)  # type: ignore[arg-type]
        assert manager.active_count == 3

        delivered = await manager.broadcast({"type": "status", "event": "snapshot"})
        assert delivered == 1
        assert healthy.sent == [{"type": "status", "event": "snapshot"}]
        assert broken.closed is True
        assert slow.closed is True
        assert manager.active_count == 1

    asyncio.run(_run())


def test_websocket_manager_close_all_disconnects_everyone() -> None:
    async def _run() -> None:
        manager = WebSocketManager()
        ws1 = _FakeWebSocket()
        ws2 = _FakeWebSocket()
        await manager.connect(ws1)  # type: ignore[arg-type]
        await manager.connect(ws2)  # type: ignore[arg-type]

        await manager.close_all(code=1001, reason="bye")
        assert manager.active_count == 0
        assert ws1.closed is True
        assert ws2.closed is True
        assert ws1.close_code == 1001

    asyncio.run(_run())


def test_websocket_manager_rejects_non_positive_timeout() -> None:
    with pytest.raises(ValueError, match="send_timeout_s"):
        WebSocketManager(send_timeout_s=0)


def test_event_builders_produce_expected_contracts() -> None:
    record = SegmentRecord(
        id=42,
        meeting_id=7,
        t_ini=65.2,
        t_fim=68.4,
        voice_id="Voz 1",
        t_falante="Ana",
        texto="Bom dia a todos.",
    )
    seg_event = build_segment_event(
        record,
        sequence=3,
        is_new_voice=True,
        is_enrolled=True,
        degraded=False,
    )
    assert seg_event["type"] == "segment"
    assert seg_event["id"] == 42
    assert seg_event["meeting_id"] == 7
    assert seg_event["sequence"] == 3
    assert seg_event["mm_ss"] == "01:05"
    assert seg_event["formatted_timestamp"] == "[01:05]"
    assert seg_event["voice_id"] == "Voz 1"
    assert seg_event["speaker_name"] == "Ana"
    assert seg_event["t_falante"] == "Ana"
    assert seg_event["texto"] == "Bom dia a todos."
    assert seg_event["text"] == "Bom dia a todos."

    detected = build_voice_detected_event(
        VoiceDetectedEvent(
            voice_id="Voz 2",
            speaker_name="Voz 2",
            segment_sequence=4,
            t_ini=70.0,
            t_fim=73.0,
        ),
        meeting_id=7,
    )
    assert detected["type"] == "voice_detected"
    assert detected["meeting_id"] == 7
    assert detected["voice_id"] == "Voz 2"
    assert detected["mm_ss"] == "01:10"

    renamed = build_voice_renamed_event(
        meeting_id=7,
        voice_id="Voz 1",
        previous_name="Voz 1",
        new_name="Ana",
        updated_count=5,
    )
    assert renamed == {
        "type": "voice_renamed",
        "meeting_id": 7,
        "voice_id": "Voz 1",
        "previous_name": "Voz 1",
        "new_name": "Ana",
        "speaker_name": "Ana",
        "updated_count": 5,
    }

    target_voice = VoiceResponse(
        voice_id="Voz 1",
        display_name="Ana",
        speaker_name="Ana",
        is_enrolled=True,
        sample_count=4,
        total_speech_s=10.5,
    )
    merged = build_voice_renamed_event(
        meeting_id=7,
        voice_id="Voz 1",
        previous_name="Voz 2",
        new_name="Ana",
        updated_count=2,
        merged=True,
        merged_from_voice_id="Voz 2",
        merged_into_voice_id="Voz 1",
        target_voice=target_voice,
    )
    assert merged["merged"] is True
    assert merged["merged_from_voice_id"] == "Voz 2"
    assert merged["merged_into_voice_id"] == "Voz 1"
    assert merged["target_voice"]["voice_id"] == "Voz 1"
    assert merged["target_voice"]["sample_count"] == 4

    now = datetime(2026, 12, 17, 15, 0, tzinfo=UTC)
    old_sink = SinkInfoResponse.from_sink_info(
        AudioSinkInfo(node_id=1, serial="s1", node_name="sink.a", description="Speakers")
    )
    new_sink = SinkInfoResponse.from_sink_info(
        AudioSinkInfo(node_id=2, serial="s2", node_name="sink.b", description="Headset")
    )
    status = StatusResponse(
        state=RecordingState.RECORDING,
        device="cpu",
        requested_device="cuda",
        fell_back_to_cpu=True,
        whisper_model="small",
        whisper_compute_type="int8",
        diarization_status="ready",
        database_available=True,
        hf_token_configured=True,
        save_wav_default=False,
        active_meeting=MeetingSummaryResponse(
            id=7,
            data=now,
            titulo="Daily",
            wav_path="/tmp/test.wav",
            segment_count=2,
            voices=[],
        ),
        started_at=now,
        elapsed_s=12.5,
        sink=new_sink,
        voices=[
            VoiceResponse(
                voice_id="Voz 1",
                display_name="Ana",
                speaker_name="Ana",
                is_enrolled=True,
                sample_count=2,
                total_speech_s=6.0,
            )
        ],
    )
    snapshot = build_status_event(event="snapshot", status=status)
    assert snapshot["type"] == "status"
    assert snapshot["event"] == "snapshot"
    assert snapshot["meeting_id"] == 7
    assert snapshot["fell_back_to_cpu"] is True
    assert len(snapshot["voices"]) == 1

    sink_evt = build_status_event(
        event="sink_changed",
        status=status,
        previous_sink=old_sink,
        message="Switched sink",
    )
    assert sink_evt["previous_sink"]["node_name"] == "sink.a"
    assert sink_evt["sink"]["node_name"] == "sink.b"
    assert "voices" not in sink_evt

    err = build_error_event(
        code="missing_hf_token",
        message="HF_TOKEN is missing",
        hint="Set HF_TOKEN",
        state=RecordingState.RECORDING,
        recoverable=True,
    )
    assert err == {
        "type": "error",
        "code": "missing_hf_token",
        "message": "HF_TOKEN is missing",
        "hint": "Set HF_TOKEN",
        "state": "recording",
        "recoverable": True,
    }
