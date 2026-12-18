"""Web interface and API module (FastAPI + WebSocket + static assets)."""

from __future__ import annotations

from web.app import DEFAULT_STATIC_DIR, create_app
from web.schemas import (
    EnrollVoiceRequest,
    MeetingDetailResponse,
    MeetingListResponse,
    MeetingSummaryResponse,
    RecordingActionResponse,
    RecordingConflictError,
    RecordingNotActiveError,
    RecordingState,
    ResourceNotFoundError,
    SegmentResponse,
    ServiceUnavailableError,
    SinkInfoResponse,
    StartRecordingRequest,
    StatusResponse,
    VoiceEnrollmentResponse,
    VoiceResponse,
    WebError,
    sanitize_web_error,
)
from web.session import RecordingSessionManager
from web.ws import (
    WebSocketManager,
    build_error_event,
    build_segment_event,
    build_status_event,
    build_voice_detected_event,
    build_voice_renamed_event,
)

__all__ = [
    "DEFAULT_STATIC_DIR",
    "EnrollVoiceRequest",
    "MeetingDetailResponse",
    "MeetingListResponse",
    "MeetingSummaryResponse",
    "RecordingActionResponse",
    "RecordingConflictError",
    "RecordingNotActiveError",
    "RecordingSessionManager",
    "RecordingState",
    "ResourceNotFoundError",
    "SegmentResponse",
    "ServiceUnavailableError",
    "SinkInfoResponse",
    "StartRecordingRequest",
    "StatusResponse",
    "VoiceEnrollmentResponse",
    "VoiceResponse",
    "WebError",
    "WebSocketManager",
    "build_error_event",
    "build_segment_event",
    "build_status_event",
    "build_voice_detected_event",
    "build_voice_renamed_event",
    "create_app",
    "sanitize_web_error",
]
