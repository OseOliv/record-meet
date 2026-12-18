"""FastAPI application factory, lifespan management and centralized error handlers."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from config import Settings
from storage.database import DatabaseManager
from storage.models import (
    DatabaseConnectionError,
    MeetingNotFoundError,
    StorageConfigurationError,
    StorageError,
)
from storage.repository import MeetingRepository
from web.routes import router
from web.schemas import (
    RecordingConflictError,
    RecordingNotActiveError,
    ResourceNotFoundError,
    ServiceUnavailableError,
    sanitize_web_error,
)
from web.session import RecordingSessionManager
from web.ws import WebSocketManager

logger = logging.getLogger(__name__)

DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _error_response(status_code: int, exc: Exception, settings: Settings) -> JSONResponse:
    safe_detail = sanitize_web_error(str(exc), settings)
    return JSONResponse(status_code=status_code, content={"detail": safe_detail})


def create_app(
    settings: Settings | None = None,
    *,
    db_manager: DatabaseManager | None = None,
    repository: MeetingRepository | None = None,
    session_manager: RecordingSessionManager | None = None,
    ws_manager: WebSocketManager | None = None,
    static_dir: Path | None = None,
    auto_migrate: bool = True,
) -> FastAPI:
    """Create and configure the local Record Meet FastAPI application."""
    resolved_settings = settings or Settings()
    resolved_static_dir = Path(static_dir) if static_dir is not None else DEFAULT_STATIC_DIR
    resolved_ws_manager = ws_manager or (
        session_manager.ws_manager if session_manager is not None else WebSocketManager()
    )
    resolved_session_manager = session_manager or RecordingSessionManager(
        resolved_settings,
        repository=repository,
        ws_manager=resolved_ws_manager,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_db_manager: DatabaseManager | None = None

        if resolved_session_manager.repository is None:
            if repository is not None:
                resolved_session_manager.set_repository(repository, available=True)
            else:
                active_db: DatabaseManager | None = db_manager
                if active_db is None and resolved_settings.has_database_url:
                    try:
                        owned_db_manager = DatabaseManager.from_settings(resolved_settings)
                        active_db = owned_db_manager
                    except StorageError as exc:
                        safe_msg = sanitize_web_error(str(exc), resolved_settings)
                        logger.warning("Failed to configure PostgreSQL database: %s", safe_msg)
                        resolved_session_manager.set_repository(
                            None,
                            available=False,
                            error=safe_msg,
                        )

                if active_db is not None:
                    try:
                        if auto_migrate:
                            await asyncio.to_thread(active_db.run_migrations)
                        else:
                            await asyncio.to_thread(active_db.check_connection)
                        resolved_session_manager.set_repository(
                            MeetingRepository(active_db),
                            available=True,
                        )
                    except StorageError as exc:
                        safe_msg = sanitize_web_error(str(exc), resolved_settings)
                        logger.warning("PostgreSQL unavailable at startup: %s", safe_msg)
                        resolved_session_manager.set_repository(
                            None,
                            available=False,
                            error=safe_msg,
                        )
                elif not resolved_settings.has_database_url:
                    resolved_session_manager.set_repository(
                        None,
                        available=False,
                        error="DATABASE_URL is not configured.",
                    )

        try:
            yield
        finally:
            await resolved_session_manager.shutdown()
            await resolved_ws_manager.close_all()
            if owned_db_manager is not None:
                owned_db_manager.dispose()

    app = FastAPI(
        title="Record Meet",
        description="Local meeting recorder with real-time transcription and speaker diarization.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.ws_manager = resolved_ws_manager
    app.state.session_manager = resolved_session_manager
    app.state.static_dir = resolved_static_dir

    @app.exception_handler(RecordingConflictError)
    async def _handle_recording_conflict(
        _request: Request,
        exc: RecordingConflictError,
    ) -> JSONResponse:
        return _error_response(409, exc, resolved_settings)

    @app.exception_handler(RecordingNotActiveError)
    async def _handle_recording_not_active(
        _request: Request,
        exc: RecordingNotActiveError,
    ) -> JSONResponse:
        return _error_response(409, exc, resolved_settings)

    @app.exception_handler(ResourceNotFoundError)
    async def _handle_resource_not_found(
        _request: Request,
        exc: ResourceNotFoundError,
    ) -> JSONResponse:
        return _error_response(404, exc, resolved_settings)

    @app.exception_handler(MeetingNotFoundError)
    async def _handle_meeting_not_found(
        _request: Request,
        exc: MeetingNotFoundError,
    ) -> JSONResponse:
        return _error_response(404, exc, resolved_settings)

    @app.exception_handler(ServiceUnavailableError)
    async def _handle_service_unavailable(
        _request: Request,
        exc: ServiceUnavailableError,
    ) -> JSONResponse:
        return _error_response(503, exc, resolved_settings)

    @app.exception_handler(StorageConfigurationError)
    async def _handle_storage_config_error(
        _request: Request,
        exc: StorageConfigurationError,
    ) -> JSONResponse:
        return _error_response(503, exc, resolved_settings)

    @app.exception_handler(DatabaseConnectionError)
    async def _handle_db_connection_error(
        _request: Request,
        exc: DatabaseConnectionError,
    ) -> JSONResponse:
        return _error_response(503, exc, resolved_settings)

    @app.exception_handler(StorageError)
    async def _handle_storage_error(
        _request: Request,
        exc: StorageError,
    ) -> JSONResponse:
        return _error_response(500, exc, resolved_settings)

    if resolved_static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(resolved_static_dir)), name="static")

    app.include_router(router)
    return app
