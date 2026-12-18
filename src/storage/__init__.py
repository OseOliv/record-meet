"""Persistence and transcript export module (PostgreSQL + .txt/.md)."""

from __future__ import annotations

from storage.database import DatabaseManager, run_migrations
from storage.exporter import (
    ExportFormat,
    build_export_filename,
    export_transcript,
    render_markdown,
    render_txt,
    write_transcript_export,
)
from storage.models import (
    DatabaseConfig,
    DatabaseConnectionError,
    MeetingNotFoundError,
    MeetingRecord,
    MigrationError,
    SegmentRecord,
    StorageConfigurationError,
    StorageError,
    VoiceRecord,
    VoiceRenameResult,
    normalize_database_url,
    sanitize_database_url,
    sanitize_error_message,
)
from storage.repository import MeetingRepository
from storage.schema import Base, MeetingORM, SegmentORM, VoiceORM

__all__ = [
    "Base",
    "DatabaseConfig",
    "DatabaseConnectionError",
    "DatabaseManager",
    "ExportFormat",
    "MeetingNotFoundError",
    "MeetingORM",
    "MeetingRecord",
    "MeetingRepository",
    "MigrationError",
    "SegmentORM",
    "SegmentRecord",
    "StorageConfigurationError",
    "StorageError",
    "VoiceORM",
    "VoiceRecord",
    "VoiceRenameResult",
    "build_export_filename",
    "export_transcript",
    "normalize_database_url",
    "render_markdown",
    "render_txt",
    "run_migrations",
    "sanitize_database_url",
    "sanitize_error_message",
    "write_transcript_export",
]
