"""End-to-end FastAPI REST and WebSocket tests using TestClient (fully offline)."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from test_web_session import (
    InMemoryMeetingRepository,
    _FakeCapture,
    _FakeDiarizer,
    _FakeStreamingTranscriber,
)

from audio.models import AudioCaptureConfig, AudioChunk, PipeWireUnavailableError
from config import Settings
from diarization.models import DiarizedSegment, VoiceProfile
from diarization.session import SpeakerDiarizationSession
from storage.models import DatabaseConnectionError
from transcription.models import TranscribedSegment
from web.app import create_app
from web.session import RecordingSessionManager


def _build_test_client(
    *,
    settings: Settings | None = None,
    repo: InMemoryMeetingRepository | None = None,
    capture_factory: Any = None,
    flush_segments: list[TranscribedSegment] | None = None,
    chunks_to_emit: list[AudioChunk] | None = None,
) -> tuple[TestClient, InMemoryMeetingRepository]:
    resolved_settings = settings or Settings(_env_file=None, device="cpu")
    resolved_repo = repo if repo is not None else InMemoryMeetingRepository()

    def _default_capture(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
        return _FakeCapture(cfg, cb, chunks_to_emit=chunks_to_emit or [])

    manager = RecordingSessionManager(
        resolved_settings,
        repository=resolved_repo,  # type: ignore[arg-type]
        capture_factory=capture_factory or _default_capture,
        transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(
            flush_segments=flush_segments or []
        ),
        diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
            c,
            diarizer=_FakeDiarizer(c),
            on_voice_detected=vd,
            on_status=st,
        ),
    )
    app = create_app(
        resolved_settings,
        session_manager=manager,
        auto_migrate=False,
    )
    return TestClient(app), resolved_repo


def test_root_serves_html_and_no_open_cors() -> None:
    client, _ = _build_test_client()
    with client:
        response = client.get("/", headers={"Origin": "https://evil.example"})
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Record Meet" in response.text
        assert "access-control-allow-origin" not in response.headers

        static_resp = client.get("/static/index.html")
        assert static_resp.status_code == 200
        assert "text/html" in static_resp.headers["content-type"]
        assert "Record Meet" in static_resp.text


def test_status_and_recording_start_stop_and_conflicts() -> None:
    chunk = AudioChunk(
        pcm_s16le=b"\x00\x00" * 1600,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        sequence=0,
        timestamp_s=0.0,
        duration_s=1.0,
        sink_name="alsa_output.default",
    )
    client, repo = _build_test_client(chunks_to_emit=[chunk])
    with client:
        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert status_body["state"] == "idle"
        assert status_body["device"] == "cpu"
        assert status_body["database_available"] is True
        assert status_body["active_meeting"] is None

        # Stopping while idle returns 409.
        stop_idle = client.post("/api/recordings/stop")
        assert stop_idle.status_code == 409

        # Start recording with empty body works.
        start_resp = client.post("/api/recordings/start")
        assert start_resp.status_code == 200
        start_body = start_resp.json()
        assert start_body["status"]["state"] == "recording"
        meeting_id = start_body["meeting"]["id"]

        # Starting a second recording concurrently returns 409.
        conflict_resp = client.post("/api/recordings/start", json={"titulo": "Duplicate"})
        assert conflict_resp.status_code == 409

        # Stop recording cleanly.
        stop_resp = client.post("/api/recordings/stop")
        assert stop_resp.status_code == 200
        stop_body = stop_resp.json()
        assert stop_body["status"]["state"] == "idle"
        assert stop_body["meeting"]["id"] == meeting_id
        assert len(repo.segments[meeting_id]) == 1


def test_start_recording_pipewire_failure_returns_503_and_leaves_no_orphan() -> None:
    def failing_capture(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
        return _FakeCapture(
            cfg,
            cb,
            start_error=PipeWireUnavailableError("pw-record missing"),
        )

    client, repo = _build_test_client(capture_factory=failing_capture)
    with client:
        resp = client.post("/api/recordings/start", json={"title": "Should not persist"})
        assert resp.status_code == 503
        assert len(repo.meetings) == 0


def test_websocket_snapshot_ping_pong_and_live_events() -> None:
    chunk = AudioChunk(
        pcm_s16le=b"\x00\x00" * 1600,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        sequence=0,
        timestamp_s=5.0,
        duration_s=1.0,
        sink_name="alsa_output.default",
    )
    client, _ = _build_test_client(chunks_to_emit=[chunk])
    with client:
        with client.websocket_connect("/ws") as ws:
            snapshot = ws.receive_json()
            assert snapshot["type"] == "status"
            assert snapshot["event"] == "snapshot"
            assert snapshot["state"] == "idle"
            assert "voices" in snapshot

            ws.send_text("ping")
            assert ws.receive_json() == {"type": "pong"}

            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}

            start_resp = client.post("/api/recordings/start", json={"titulo": "Live WS"})
            assert start_resp.status_code == 200
            meeting_id = start_resp.json()["meeting"]["id"]

            received: list[dict[str, Any]] = []
            for _ in range(10):
                evt = ws.receive_json()
                received.append(evt)
                if evt["type"] == "segment":
                    break

            segment_events = [e for e in received if e["type"] == "segment"]
            assert len(segment_events) == 1
            seg = segment_events[0]
            assert seg["meeting_id"] == meeting_id
            assert isinstance(seg["id"], int)
            assert seg["mm_ss"] == "00:05"
            assert seg["voice_id"] == "Voz 1"
            assert seg["texto"] == "Fala 0"

            # Rename voice via PATCH with URL-encoded voice_id ("Voz%201").
            rename_resp = client.patch(
                f"/api/meetings/{meeting_id}/voices/Voz%201",
                json={"name": "Joana"},
            )
            assert rename_resp.status_code == 200
            assert rename_resp.json()["speaker_name"] == "Joana"

            renamed_evt = ws.receive_json()
            assert renamed_evt["type"] == "voice_renamed"
            assert renamed_evt["voice_id"] == "Voz 1"
            assert renamed_evt["new_name"] == "Joana"

            stop_resp = client.post("/api/recordings/stop")
            assert stop_resp.status_code == 200


def test_meetings_rest_endpoints_voice_enrollment_and_export() -> None:
    client, repo = _build_test_client()
    meeting = repo.create_meeting(titulo="Alinhamento Q4")
    repo.upsert_voice(
        meeting.id,
        VoiceProfile(voice_id="Voz 1", centroid=np.array([1.0, 0.0], dtype=np.float32)),
    )
    repo.add_diarized_segment(
        meeting.id,
        DiarizedSegment(
            sequence=0,
            t_ini=12.0,
            t_fim=16.0,
            text="Vamos revisar as metas.",
            voice_id="Voz 1",
            speaker_name="Voz 1",
        ),
    )

    with client:
        list_resp = client.get("/api/meetings?limit=10&offset=0")
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["count"] == 1
        assert list_body["meetings"][0]["id"] == meeting.id
        assert list_body["meetings"][0]["segment_count"] == 1
        assert "centroid" not in list_body["meetings"][0]["voices"][0]

        # POST voice rename using display_name fallback.
        post_rename = client.post(
            f"/api/meetings/{meeting.id}/voices/Voz%201",
            json={"display_name": "Pedro"},
        )
        assert post_rename.status_code == 200
        assert post_rename.json()["speaker_name"] == "Pedro"
        assert post_rename.json()["updated_segments"] == 1

        # Blank name returns 422.
        blank_resp = client.patch(
            f"/api/meetings/{meeting.id}/voices/Voz%201",
            json={"name": "   "},
        )
        assert blank_resp.status_code == 422

        # Unknown voice returns 404.
        missing_voice = client.post(
            f"/api/meetings/{meeting.id}/voices/Voz%2099",
            json={"name": "Ghost"},
        )
        assert missing_voice.status_code == 404

        # Meeting detail recovers segments (reconnection scenario) with updated speaker.
        detail_resp = client.get(f"/api/meetings/{meeting.id}")
        assert detail_resp.status_code == 200
        detail_body = detail_resp.json()
        assert detail_body["titulo"] == "Alinhamento Q4"
        assert len(detail_body["segments"]) == 1
        assert detail_body["segments"][0]["speaker_name"] == "Pedro"
        assert detail_body["segments"][0]["mm_ss"] == "00:12"

        # Nonexistent meeting returns 404; invalid id=0 returns 422.
        assert client.get("/api/meetings/999").status_code == 404
        assert client.get("/api/meetings/0").status_code == 422

        # Export TXT.
        txt_resp = client.get(f"/api/meetings/{meeting.id}/export?format=txt")
        assert txt_resp.status_code == 200
        assert txt_resp.headers["content-type"].startswith("text/plain; charset=utf-8")
        assert "attachment; filename=" in txt_resp.headers["content-disposition"]
        assert txt_resp.headers["content-disposition"].endswith('.txt"')
        assert "[00:12] Pedro: Vamos revisar as metas." in txt_resp.text

        # Export Markdown.
        md_resp = client.get(f"/api/meetings/{meeting.id}/export?format=md")
        assert md_resp.status_code == 200
        assert md_resp.headers["content-type"].startswith("text/markdown; charset=utf-8")
        assert md_resp.headers["content-disposition"].endswith('.md"')
        assert "# Alinhamento Q4" in md_resp.text
        assert "[00:12] **Pedro**: Vamos revisar as metas." in md_resp.text

        # Invalid export format returns 422; missing meeting returns 404.
        assert client.get(f"/api/meetings/{meeting.id}/export?format=pdf").status_code == 422
        assert client.get("/api/meetings/999/export?format=txt").status_code == 404


def test_app_boots_gracefully_when_database_unavailable_and_redacts_secrets() -> None:
    settings = Settings(
        _env_file=None,
        device="cpu",
        database_url="postgresql://admin:topsecret99@localhost:5432/record_meet",
        hf_token="hf_secret_abc_123",
    )

    class _FailingDBManager:
        def run_migrations(self) -> None:
            raise DatabaseConnectionError(
                "Connection failed for postgresql://admin:topsecret99@localhost:5432/record_meet "
                "with token hf_secret_abc_123"
            )

        def dispose(self) -> None:
            pass

    app = create_app(
        settings,
        db_manager=_FailingDBManager(),  # type: ignore[arg-type]
        auto_migrate=True,
    )
    with TestClient(app) as client:
        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        body = status_resp.json()
        assert body["database_available"] is False
        assert body["last_error"] is not None
        assert "topsecret99" not in body["last_error"]
        assert "hf_secret_abc_123" not in body["last_error"]

        meetings_resp = client.get("/api/meetings")
        assert meetings_resp.status_code == 503
        assert "topsecret99" not in meetings_resp.text
        assert "hf_secret_abc_123" not in meetings_resp.text


def test_shutdown_stops_active_recording_cleanly() -> None:
    started_captures: list[_FakeCapture] = []

    def capture_factory(cfg: AudioCaptureConfig, cb: Any) -> _FakeCapture:
        cap = _FakeCapture(cfg, cb)
        started_captures.append(cap)
        return cap

    client, _ = _build_test_client(capture_factory=capture_factory)
    with client:
        resp = client.post("/api/recordings/start")
        assert resp.status_code == 200
        assert started_captures[0].started is True
        assert started_captures[0].stopped is False

    # Exiting TestClient triggers lifespan shutdown which must stop the capture.
    assert started_captures[0].stopped is True


def test_api_start_recording_with_capture_mic_and_export() -> None:
    from test_web_session import _FakeSourceCapture

    sink_chunk = AudioChunk(
        pcm_s16le=b"\x00\x00" * 1600,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        sequence=0,
        timestamp_s=5.0,
        duration_s=1.0,
        sink_name="alsa_output.default",
        source_kind="sink",
    )
    mic_chunk = AudioChunk(
        pcm_s16le=b"\x00\x00" * 1600,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        sequence=0,
        timestamp_s=2.0,
        duration_s=1.0,
        sink_name="alsa_input.usb-mic",
        source_kind="source",
    )

    settings = Settings(_env_file=None, device="cpu", mic_speaker_name="Você")
    repo = InMemoryMeetingRepository()
    manager = RecordingSessionManager(
        settings,
        repository=repo,  # type: ignore[arg-type]
        capture_factory=lambda cfg, cb: _FakeCapture(cfg, cb, chunks_to_emit=[sink_chunk]),
        source_capture_factory=lambda cfg, cb: _FakeSourceCapture(
            cfg, cb, chunks_to_emit=[mic_chunk]
        ),
        transcriber_factory=lambda _c, _w: _FakeStreamingTranscriber(),
        diarization_session_factory=lambda c, _d, vd, st: SpeakerDiarizationSession(
            c, diarizer=_FakeDiarizer(c), on_voice_detected=vd, on_status=st
        ),
    )
    app = create_app(settings, session_manager=manager, auto_migrate=False)
    with TestClient(app) as client:
        status_body = client.get("/api/status").json()
        assert status_body["capture_mic_default"] is False
        assert status_body["capture_mic"] is False
        assert status_body["mic_status"] == "disabled"
        assert status_body["source"] is None
        assert status_body["mic_speaker_name"] == "Você"

        start_resp = client.post(
            "/api/recordings/start",
            json={"titulo": "Com Microfone", "capture_mic": True},
        )
        assert start_resp.status_code == 200
        start_body = start_resp.json()
        assert start_body["status"]["capture_mic"] is True
        assert start_body["status"]["mic_status"] == "active"
        assert start_body["status"]["source"]["node_name"] == "alsa_input.usb-mic"
        meeting_id = start_body["meeting"]["id"]

        stop_resp = client.post("/api/recordings/stop")
        assert stop_resp.status_code == 200

        txt_resp = client.get(f"/api/meetings/{meeting_id}/export?format=txt")
        assert txt_resp.status_code == 200
        lines = [line for line in txt_resp.text.splitlines() if line.startswith("[")]
        assert len(lines) == 2
        assert lines[0].startswith("[00:02] Você:")
        assert lines[1].startswith("[00:05] Voz 1:")

        md_resp = client.get(f"/api/meetings/{meeting_id}/export?format=md")
        assert md_resp.status_code == 200
        assert "[00:02] **Você**:" in md_resp.text
        assert "[00:05] **Voz 1**:" in md_resp.text


def test_voice_rename_to_existing_name_merges_and_broadcasts_ws_event() -> None:
    repo = InMemoryMeetingRepository()
    meeting = repo.create_meeting(titulo="Merge API")
    repo.upsert_voice(
        meeting.id,
        VoiceProfile(
            voice_id="Voz 1",
            display_name="Maria",
            centroid=np.array([1.0, 0.0], dtype=np.float32),
            sample_count=2,
            total_speech_s=5.0,
        ),
    )
    repo.upsert_voice(
        meeting.id,
        VoiceProfile(
            voice_id="Voz 2",
            display_name=None,
            centroid=np.array([0.0, 1.0], dtype=np.float32),
            sample_count=1,
            total_speech_s=2.5,
        ),
    )
    repo.add_diarized_segment(
        meeting.id,
        DiarizedSegment(
            sequence=0,
            t_ini=1.0,
            t_fim=3.0,
            text="Oi",
            voice_id="Voz 1",
            speaker_name="Maria",
        ),
    )
    repo.add_diarized_segment(
        meeting.id,
        DiarizedSegment(
            sequence=1,
            t_ini=4.0,
            t_fim=6.0,
            text="Tudo bem",
            voice_id="Voz 2",
            speaker_name="Voz 2",
        ),
    )

    client, _ = _build_test_client(repo=repo)
    with client:
        with client.websocket_connect("/ws") as ws:
            _snapshot = ws.receive_json()
            resp = client.patch(
                f"/api/meetings/{meeting.id}/voices/Voz%202",
                json={"name": "  maria "},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["merged"] is True
            assert body["voice_id"] == "Voz 1"
            assert body["speaker_name"] == "Maria"
            assert body["merged_from_voice_id"] == "Voz 2"
            assert body["merged_into_voice_id"] == "Voz 1"
            assert body["target_voice"]["sample_count"] == 3

            ws_evt = ws.receive_json()
            assert ws_evt["type"] == "voice_renamed"
            assert ws_evt["merged"] is True
            assert ws_evt["merged_from_voice_id"] == "Voz 2"
            assert ws_evt["merged_into_voice_id"] == "Voz 1"
            assert ws_evt["target_voice"]["voice_id"] == "Voz 1"

        detail = client.get(f"/api/meetings/{meeting.id}").json()
        assert [v["voice_id"] for v in detail["voices"]] == ["Voz 1"]
        assert all(seg["voice_id"] == "Voz 1" for seg in detail["segments"])
        assert all(seg["speaker_name"] == "Maria" for seg in detail["segments"])
