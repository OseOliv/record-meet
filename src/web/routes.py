"""REST API, WebSocket and root HTML routes for the Record Meet local server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Body, Query, Request, Response, WebSocket
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from starlette.websockets import WebSocketDisconnect

from storage.exporter import build_export_filename, export_transcript
from web.schemas import (
    EnrollVoiceRequest,
    MeetingDetailResponse,
    MeetingListResponse,
    MeetingSummaryResponse,
    RecordingActionResponse,
    ResourceNotFoundError,
    StartRecordingRequest,
    StatusResponse,
    VoiceEnrollmentResponse,
)
from web.session import RecordingSessionManager

router = APIRouter()


def _get_session_manager(request: Request) -> RecordingSessionManager:
    return request.app.state.session_manager


@router.get("/", include_in_schema=False)
async def serve_index(request: Request) -> FileResponse:
    """Serve the local HTML entrypoint."""
    static_dir: Path = request.app.state.static_dir
    index_path = static_dir / "index.html"
    if not index_path.is_file():
        raise ResourceNotFoundError("Frontend index.html was not found.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@router.get("/api/status", response_model=StatusResponse)
async def get_status(request: Request) -> StatusResponse:
    """Return current recording state, inference device, diarization and active meeting status."""
    manager = _get_session_manager(request)
    return manager.get_status()


@router.post("/api/recordings/start", response_model=RecordingActionResponse)
async def start_recording(
    request: Request,
    payload: Annotated[StartRecordingRequest | None, Body()] = None,
) -> RecordingActionResponse:
    """Start a new live meeting recording session."""
    manager = _get_session_manager(request)
    titulo = payload.resolved_title() if payload is not None else None
    save_wav = payload.save_wav if payload is not None else None
    capture_mic = payload.capture_mic if payload is not None else None
    return await manager.start_recording(
        titulo=titulo,
        save_wav=save_wav,
        capture_mic=capture_mic,
    )


@router.post("/api/recordings/stop", response_model=RecordingActionResponse)
async def stop_recording(request: Request) -> RecordingActionResponse:
    """Stop the active recording session and drain buffered audio."""
    manager = _get_session_manager(request)
    return await manager.stop_recording()


@router.post(
    "/api/meetings/{meeting_id}/voices/{voice_id}",
    response_model=VoiceEnrollmentResponse,
)
@router.patch(
    "/api/meetings/{meeting_id}/voices/{voice_id}",
    response_model=VoiceEnrollmentResponse,
)
async def enroll_voice(
    request: Request,
    payload: EnrollVoiceRequest,
    meeting_id: Annotated[int, PathParam(ge=1)],
    voice_id: Annotated[str, PathParam(min_length=1)],
) -> VoiceEnrollmentResponse:
    """Enroll or rename a speaker voice for an active or historical meeting."""
    manager = _get_session_manager(request)
    return await manager.enroll_voice(meeting_id, voice_id, payload.resolved_name)


@router.get("/api/meetings", response_model=MeetingListResponse)
async def list_meetings(
    request: Request,
    limit: Annotated[int | None, Query(ge=1, le=500)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> MeetingListResponse:
    """List persisted meetings ordered from most recent to oldest."""
    manager = _get_session_manager(request)
    repo = manager.require_repository()
    records = await asyncio.to_thread(
        repo.list_meetings,
        include_segments=False,
        include_voices=True,
        limit=limit,
        offset=offset,
    )
    items = [MeetingSummaryResponse.from_meeting_record(record) for record in records]
    return MeetingListResponse(meetings=items, count=len(items))


@router.get("/api/meetings/{meeting_id}", response_model=MeetingDetailResponse)
async def get_meeting(
    request: Request,
    meeting_id: Annotated[int, PathParam(ge=1)],
) -> MeetingDetailResponse:
    """Fetch a meeting with all persisted transcript segments and voices."""
    manager = _get_session_manager(request)
    repo = manager.require_repository()
    record = await asyncio.to_thread(
        repo.get_meeting,
        meeting_id,
        include_segments=True,
        include_voices=True,
    )
    if record is None:
        raise ResourceNotFoundError(f"Meeting with id={meeting_id} was not found.")
    return MeetingDetailResponse.from_meeting_record(record)


@router.get("/api/meetings/{meeting_id}/export")
async def export_meeting(
    request: Request,
    meeting_id: Annotated[int, PathParam(ge=1)],
    fmt: Annotated[Literal["txt", "md"], Query(alias="format")] = "txt",
) -> Response:
    """Export a meeting transcript as UTF-8 ``.txt`` or ``.md`` attachment."""
    manager = _get_session_manager(request)
    repo = manager.require_repository()
    record = await asyncio.to_thread(
        repo.get_meeting,
        meeting_id,
        include_segments=True,
        include_voices=False,
    )
    if record is None:
        raise ResourceNotFoundError(f"Meeting with id={meeting_id} was not found.")

    content = export_transcript(record, fmt)
    filename = build_export_filename(record, fmt)
    media_type = "text/plain; charset=utf-8" if fmt == "txt" else "text/markdown; charset=utf-8"
    return Response(
        content=content.encode("utf-8"),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Live WebSocket stream for transcript segments, voice updates and server status."""
    manager: RecordingSessionManager = websocket.app.state.session_manager
    ws_manager = manager.ws_manager

    await ws_manager.connect(websocket)
    try:
        sent = await ws_manager.send_json(websocket, manager.build_status_snapshot_event())
        if not sent:
            return

        while True:
            raw_message = await websocket.receive_text()
            if _is_ping_message(raw_message):
                ok = await ws_manager.send_json(websocket, {"type": "pong"})
                if not ok:
                    return
    except WebSocketDisconnect:
        pass
    finally:
        await ws_manager.disconnect(websocket)


def _is_ping_message(raw: str) -> bool:
    stripped = raw.strip()
    if stripped.lower() == "ping":
        return True
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return False
        if isinstance(parsed, dict) and parsed.get("type") == "ping":
            return True
    return False
