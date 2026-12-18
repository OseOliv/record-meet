"""Repository layer for persisting meetings, transcript segments and speaker voices."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, selectinload

from diarization.models import DiarizedSegment, VoiceProfile
from storage.database import DatabaseManager
from storage.models import (
    MeetingNotFoundError,
    MeetingRecord,
    SegmentRecord,
    VoiceRecord,
    VoiceRenameResult,
)
from storage.schema import MeetingORM, SegmentORM, VoiceORM


def _validate_positive_id(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_finite_non_negative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return float(value)


def _validate_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _ensure_utc_datetime(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if not isinstance(value, datetime):
        raise ValueError(f"data must be a datetime instance or None, got {type(value).__name__}")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _combine_centroids(
    target_centroid: list[float] | tuple[float, ...] | None,
    target_weight: float,
    source_centroid: list[float] | tuple[float, ...] | None,
    source_weight: float,
) -> list[float] | None:
    """Combine two optional centroids via weighted L2-normalized sum."""
    if target_centroid is None and source_centroid is None:
        return None
    if target_centroid is None:
        return [float(v) for v in source_centroid]  # type: ignore[union-attr]
    if source_centroid is None:
        return [float(v) for v in target_centroid]

    target_arr = np.asarray(target_centroid, dtype=np.float64)
    source_arr = np.asarray(source_centroid, dtype=np.float64)
    if target_arr.ndim != 1 or source_arr.ndim != 1 or target_arr.shape != source_arr.shape:
        return [float(v) for v in target_centroid]

    t_w = max(float(target_weight), 1e-6)
    s_w = max(float(source_weight), 1e-6)
    combined = (target_arr * t_w) + (source_arr * s_w)
    norm = float(np.linalg.norm(combined))
    if math.isfinite(norm) and norm > 0.0:
        unit = (combined / norm).astype(np.float32)
        return [float(v) for v in unit.tolist()]
    dominant = source_centroid if s_w > t_w else target_centroid
    return [float(v) for v in dominant]


def _default_meeting_title(meeting_date: datetime) -> str:
    return f"Reunião {meeting_date.strftime('%Y-%m-%d %H:%M')}"


def _segment_to_record(row: SegmentORM) -> SegmentRecord:
    return SegmentRecord(
        id=row.id,
        meeting_id=row.meeting_id,
        t_ini=row.t_ini,
        t_fim=row.t_fim,
        voice_id=row.voice_id,
        t_falante=row.t_falante,
        texto=row.texto,
    )


def _voice_to_record(row: VoiceORM) -> VoiceRecord:
    return VoiceRecord(
        id=row.id,
        meeting_id=row.meeting_id,
        voice_id=row.voice_id,
        display_name=row.display_name,
        centroid=tuple(row.centroid) if row.centroid is not None else None,
        sample_count=row.sample_count,
        total_speech_s=row.total_speech_s,
    )


def _meeting_to_record(
    row: MeetingORM,
    *,
    include_segments: bool,
    include_voices: bool,
    segment_count: int | None = None,
) -> MeetingRecord:
    segments: tuple[SegmentRecord, ...] = ()
    if include_segments:
        ordered = sorted(row.segments, key=lambda seg: (seg.t_ini, seg.id))
        segments = tuple(_segment_to_record(seg) for seg in ordered)
        count = len(segments)
    else:
        count = segment_count

    voices: tuple[VoiceRecord, ...] = ()
    if include_voices:
        ordered_voices = sorted(row.voices, key=lambda voice: voice.id)
        voices = tuple(_voice_to_record(voice) for voice in ordered_voices)

    return MeetingRecord(
        id=row.id,
        data=row.data,
        titulo=row.titulo,
        wav_path=row.wav_path,
        segments=segments,
        voices=voices,
        segment_count=count,
    )


class MeetingRepository:
    """Transactional PostgreSQL repository for meetings, segments and voices."""

    def __init__(self, db: DatabaseManager) -> None:
        if not isinstance(db, DatabaseManager):
            raise TypeError(f"db must be a DatabaseManager, got {type(db).__name__}")
        self._db = db

    @property
    def db(self) -> DatabaseManager:
        """Return the underlying ``DatabaseManager``."""
        return self._db

    @staticmethod
    def _ensure_meeting_exists(session: Session, meeting_id: int) -> None:
        exists = session.scalar(select(MeetingORM.id).where(MeetingORM.id == meeting_id))
        if exists is None:
            raise MeetingNotFoundError(f"Meeting with id={meeting_id} was not found.")

    def create_meeting(
        self,
        *,
        titulo: str | None = None,
        data: datetime | None = None,
        wav_path: str | None = None,
    ) -> MeetingRecord:
        """Create and immediately commit a new meeting record."""
        meeting_date = _ensure_utc_datetime(data)

        if titulo is not None and not isinstance(titulo, str):
            raise ValueError(f"titulo must be a string or None, got {type(titulo).__name__}")
        cleaned_title = titulo.strip() if isinstance(titulo, str) else ""
        if not cleaned_title:
            cleaned_title = _default_meeting_title(meeting_date)

        if wav_path is not None and not isinstance(wav_path, str):
            raise ValueError(f"wav_path must be a string or None, got {type(wav_path).__name__}")
        cleaned_wav = wav_path.strip() or None if isinstance(wav_path, str) else None

        with self._db.session_scope() as session:
            meeting = MeetingORM(
                data=meeting_date,
                titulo=cleaned_title,
                wav_path=cleaned_wav,
            )
            session.add(meeting)
            session.flush()
            session.refresh(meeting)
            return MeetingRecord(
                id=meeting.id,
                data=meeting.data,
                titulo=meeting.titulo,
                wav_path=meeting.wav_path,
                segments=(),
                voices=(),
                segment_count=0,
            )

    def update_meeting_title(self, meeting_id: int, titulo: str) -> MeetingRecord:
        """Update the title of an existing meeting and return the updated record."""
        _validate_positive_id(meeting_id, "meeting_id")
        cleaned_title = _validate_non_empty_str(titulo, "titulo")

        with self._db.session_scope() as session:
            meeting = session.get(MeetingORM, meeting_id)
            if meeting is None:
                raise MeetingNotFoundError(f"Meeting with id={meeting_id} was not found.")
            meeting.titulo = cleaned_title
            session.flush()
            segment_count = int(
                session.scalar(
                    select(func.count(SegmentORM.id)).where(SegmentORM.meeting_id == meeting_id)
                )
                or 0
            )
            return MeetingRecord(
                id=meeting.id,
                data=meeting.data,
                titulo=meeting.titulo,
                wav_path=meeting.wav_path,
                segments=(),
                voices=(),
                segment_count=segment_count,
            )

    def update_meeting_wav_path(self, meeting_id: int, wav_path: str | None) -> MeetingRecord:
        """Update or clear the optional WAV file path of an existing meeting."""
        _validate_positive_id(meeting_id, "meeting_id")
        if wav_path is not None and not isinstance(wav_path, str):
            raise ValueError(f"wav_path must be a string or None, got {type(wav_path).__name__}")
        cleaned_wav = wav_path.strip() or None if isinstance(wav_path, str) else None

        with self._db.session_scope() as session:
            meeting = session.get(MeetingORM, meeting_id)
            if meeting is None:
                raise MeetingNotFoundError(f"Meeting with id={meeting_id} was not found.")
            meeting.wav_path = cleaned_wav
            session.flush()
            segment_count = int(
                session.scalar(
                    select(func.count(SegmentORM.id)).where(SegmentORM.meeting_id == meeting_id)
                )
                or 0
            )
            return MeetingRecord(
                id=meeting.id,
                data=meeting.data,
                titulo=meeting.titulo,
                wav_path=meeting.wav_path,
                segments=(),
                voices=(),
                segment_count=segment_count,
            )

    def delete_meeting(self, meeting_id: int) -> bool:
        """Delete a meeting (cascading segments and voices). Returns True if deleted."""
        _validate_positive_id(meeting_id, "meeting_id")

        with self._db.session_scope() as session:
            result = session.execute(delete(MeetingORM).where(MeetingORM.id == meeting_id))
            return bool(result.rowcount and result.rowcount > 0)

    def add_segment(
        self,
        meeting_id: int,
        *,
        t_ini: float,
        t_falante: str,
        texto: str,
        t_fim: float | None = None,
        voice_id: str | None = None,
    ) -> SegmentRecord:
        """Persist a single transcript segment with immediate commit for crash durability."""
        _validate_positive_id(meeting_id, "meeting_id")
        start_s = _validate_finite_non_negative(t_ini, "t_ini")
        end_s: float | None = None
        if t_fim is not None:
            end_s = _validate_finite_non_negative(t_fim, "t_fim")
            if end_s < start_s:
                raise ValueError(f"t_fim ({end_s}) must be >= t_ini ({start_s})")

        cleaned_speaker = _validate_non_empty_str(t_falante, "t_falante")
        if not isinstance(texto, str):
            raise ValueError(f"texto must be a string, got {type(texto).__name__}")

        cleaned_voice_id: str | None = None
        if voice_id is not None:
            if not isinstance(voice_id, str):
                raise ValueError("voice_id must be a string or None")
            cleaned_voice_id = voice_id.strip() or None

        with self._db.session_scope() as session:
            self._ensure_meeting_exists(session, meeting_id)

            if cleaned_voice_id is not None:
                voice_stmt = (
                    pg_insert(VoiceORM)
                    .values(
                        meeting_id=meeting_id,
                        voice_id=cleaned_voice_id,
                        display_name=None,
                        centroid=None,
                        sample_count=1,
                        total_speech_s=0.0,
                    )
                    .on_conflict_do_nothing(index_elements=["meeting_id", "voice_id"])
                )
                session.execute(voice_stmt)

            segment = SegmentORM(
                meeting_id=meeting_id,
                t_ini=start_s,
                t_fim=end_s,
                voice_id=cleaned_voice_id,
                t_falante=cleaned_speaker,
                texto=texto,
            )
            session.add(segment)
            session.flush()
            return _segment_to_record(segment)

    def add_diarized_segment(
        self,
        meeting_id: int,
        segment: DiarizedSegment,
    ) -> SegmentRecord:
        """Persist a ``DiarizedSegment`` emitted by the Issue #4 diarization pipeline."""
        if not isinstance(segment, DiarizedSegment):
            raise TypeError(f"segment must be a DiarizedSegment, got {type(segment).__name__}")
        return self.add_segment(
            meeting_id,
            t_ini=segment.t_ini,
            t_fim=segment.t_fim,
            t_falante=segment.t_falante,
            texto=segment.texto,
            voice_id=segment.voice_id,
        )

    def upsert_voice(self, meeting_id: int, profile: VoiceProfile) -> VoiceRecord:
        """Insert or update a speaker ``VoiceProfile`` for a meeting."""
        _validate_positive_id(meeting_id, "meeting_id")
        if not isinstance(profile, VoiceProfile):
            raise TypeError(f"profile must be a VoiceProfile, got {type(profile).__name__}")

        centroid_list = [float(v) for v in profile.centroid.tolist()]

        with self._db.session_scope() as session:
            self._ensure_meeting_exists(session, meeting_id)

            insert_stmt = pg_insert(VoiceORM).values(
                meeting_id=meeting_id,
                voice_id=profile.voice_id,
                display_name=profile.display_name,
                centroid=centroid_list,
                sample_count=profile.sample_count,
                total_speech_s=float(profile.total_speech_s),
            )
            upsert_stmt = insert_stmt.on_conflict_do_update(
                index_elements=["meeting_id", "voice_id"],
                set_={
                    "display_name": func.coalesce(
                        insert_stmt.excluded.display_name,
                        VoiceORM.display_name,
                    ),
                    "centroid": insert_stmt.excluded.centroid,
                    "sample_count": insert_stmt.excluded.sample_count,
                    "total_speech_s": insert_stmt.excluded.total_speech_s,
                },
            ).returning(VoiceORM)

            row = session.execute(upsert_stmt).scalar_one()
            return _voice_to_record(row)

    def rename_or_merge_voice(
        self,
        meeting_id: int,
        voice_id: str,
        new_name: str,
        *,
        merged_profile: VoiceProfile | None = None,
    ) -> VoiceRenameResult:
        """Atomically rename a voice or merge it into an existing voice with the same name."""
        _validate_positive_id(meeting_id, "meeting_id")
        cleaned_voice_id = _validate_non_empty_str(voice_id, "voice_id")
        cleaned_name = _validate_non_empty_str(new_name, "new_name")
        if merged_profile is not None and not isinstance(merged_profile, VoiceProfile):
            raise TypeError(
                "merged_profile must be a VoiceProfile or None, "
                f"got {type(merged_profile).__name__}"
            )

        target_key = cleaned_name.casefold()

        with self._db.session_scope() as session:
            self._ensure_meeting_exists(session, meeting_id)

            rows = list(
                session.scalars(
                    select(VoiceORM).where(VoiceORM.meeting_id == meeting_id).order_by(VoiceORM.id)
                ).all()
            )
            source_row = next((row for row in rows if row.voice_id == cleaned_voice_id), None)
            previous_name = (
                (source_row.display_name or source_row.voice_id)
                if source_row is not None
                else cleaned_voice_id
            )
            target_row = next(
                (
                    row
                    for row in rows
                    if row.voice_id != cleaned_voice_id
                    and (row.display_name or row.voice_id).strip().casefold() == target_key
                ),
                None,
            )

            if target_row is not None:
                target_name = target_row.display_name or cleaned_name
                update_source_segments = (
                    update(SegmentORM)
                    .where(
                        SegmentORM.meeting_id == meeting_id,
                        or_(
                            SegmentORM.voice_id == cleaned_voice_id,
                            (SegmentORM.voice_id.is_(None))
                            & (SegmentORM.t_falante == cleaned_voice_id),
                        ),
                    )
                    .values(
                        voice_id=target_row.voice_id,
                        t_falante=target_name,
                    )
                )
                res_source = session.execute(update_source_segments)

                update_target_segments = (
                    update(SegmentORM)
                    .where(
                        SegmentORM.meeting_id == meeting_id,
                        or_(
                            SegmentORM.voice_id == target_row.voice_id,
                            (SegmentORM.voice_id.is_(None))
                            & (SegmentORM.t_falante == target_row.voice_id),
                        ),
                        (SegmentORM.t_falante != target_name) | SegmentORM.voice_id.is_(None),
                    )
                    .values(
                        t_falante=target_name,
                        voice_id=func.coalesce(SegmentORM.voice_id, target_row.voice_id),
                    )
                )
                res_target = session.execute(update_target_segments)
                updated_segments = int(res_source.rowcount or 0) + int(res_target.rowcount or 0)

                target_row.display_name = target_name
                if merged_profile is not None:
                    target_row.centroid = [float(v) for v in merged_profile.centroid.tolist()]
                    target_row.sample_count = merged_profile.sample_count
                    target_row.total_speech_s = float(merged_profile.total_speech_s)
                elif source_row is not None:
                    t_weight = (
                        float(target_row.total_speech_s)
                        if target_row.total_speech_s > 0.0
                        else float(max(target_row.sample_count, 1))
                    )
                    s_weight = (
                        float(source_row.total_speech_s)
                        if source_row.total_speech_s > 0.0
                        else float(max(source_row.sample_count, 1))
                    )
                    target_row.centroid = _combine_centroids(
                        target_row.centroid,
                        t_weight,
                        source_row.centroid,
                        s_weight,
                    )
                    target_row.sample_count = target_row.sample_count + source_row.sample_count
                    target_row.total_speech_s = float(target_row.total_speech_s) + float(
                        source_row.total_speech_s
                    )

                if source_row is not None:
                    session.delete(source_row)
                session.flush()

                return VoiceRenameResult(
                    meeting_id=meeting_id,
                    voice=_voice_to_record(target_row),
                    previous_name=previous_name,
                    updated_segments=updated_segments,
                    merged=True,
                    merged_from_voice_id=cleaned_voice_id,
                    merged_into_voice_id=target_row.voice_id,
                )

            if source_row is not None:
                source_row.display_name = cleaned_name
                session.flush()
                voice_row = source_row
            else:
                insert_stmt = pg_insert(VoiceORM).values(
                    meeting_id=meeting_id,
                    voice_id=cleaned_voice_id,
                    display_name=cleaned_name,
                    centroid=None,
                    sample_count=1,
                    total_speech_s=0.0,
                )
                upsert_stmt = insert_stmt.on_conflict_do_update(
                    index_elements=["meeting_id", "voice_id"],
                    set_={"display_name": insert_stmt.excluded.display_name},
                ).returning(VoiceORM)
                voice_row = session.execute(
                    upsert_stmt,
                    execution_options={"populate_existing": True},
                ).scalar_one()

            update_stmt = (
                update(SegmentORM)
                .where(
                    SegmentORM.meeting_id == meeting_id,
                    or_(
                        SegmentORM.voice_id == cleaned_voice_id,
                        (SegmentORM.voice_id.is_(None))
                        & (SegmentORM.t_falante == cleaned_voice_id),
                    ),
                )
                .values(
                    t_falante=cleaned_name,
                    voice_id=func.coalesce(SegmentORM.voice_id, cleaned_voice_id),
                )
            )
            result = session.execute(update_stmt)
            return VoiceRenameResult(
                meeting_id=meeting_id,
                voice=_voice_to_record(voice_row),
                previous_name=previous_name,
                updated_segments=int(result.rowcount or 0),
                merged=False,
            )

    def rename_voice(self, meeting_id: int, voice_id: str, new_name: str) -> int:
        """Atomically rename a voice and retroactively update matching meeting segments."""
        return self.rename_or_merge_voice(meeting_id, voice_id, new_name).updated_segments

    def list_voices(self, meeting_id: int) -> list[VoiceRecord]:
        """Return all persisted voices for a meeting ordered by creation."""
        _validate_positive_id(meeting_id, "meeting_id")

        with self._db.session_scope() as session:
            self._ensure_meeting_exists(session, meeting_id)
            rows = session.scalars(
                select(VoiceORM).where(VoiceORM.meeting_id == meeting_id).order_by(VoiceORM.id)
            ).all()
            return [_voice_to_record(row) for row in rows]

    def get_meeting(
        self,
        meeting_id: int,
        *,
        include_segments: bool = True,
        include_voices: bool = False,
    ) -> MeetingRecord | None:
        """Fetch a meeting by ID with optional segments and voices, or None if missing."""
        _validate_positive_id(meeting_id, "meeting_id")

        with self._db.session_scope() as session:
            stmt = select(MeetingORM).where(MeetingORM.id == meeting_id)
            if include_segments:
                stmt = stmt.options(selectinload(MeetingORM.segments))
            if include_voices:
                stmt = stmt.options(selectinload(MeetingORM.voices))

            row = session.scalar(stmt)
            if row is None:
                return None

            segment_count: int | None = None
            if not include_segments:
                segment_count = int(
                    session.scalar(
                        select(func.count(SegmentORM.id)).where(
                            SegmentORM.meeting_id == meeting_id
                        )
                    )
                    or 0
                )

            return _meeting_to_record(
                row,
                include_segments=include_segments,
                include_voices=include_voices,
                segment_count=segment_count,
            )

    def get_segments(self, meeting_id: int) -> list[SegmentRecord]:
        """Return all transcript segments for a meeting ordered by ``(t_ini, id)``."""
        _validate_positive_id(meeting_id, "meeting_id")

        with self._db.session_scope() as session:
            self._ensure_meeting_exists(session, meeting_id)
            rows = session.scalars(
                select(SegmentORM)
                .where(SegmentORM.meeting_id == meeting_id)
                .order_by(SegmentORM.t_ini.asc(), SegmentORM.id.asc())
            ).all()
            return [_segment_to_record(row) for row in rows]

    def list_meetings(
        self,
        *,
        include_segments: bool = True,
        include_voices: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[MeetingRecord]:
        """List meetings ordered from most recent to oldest without N+1 queries."""
        if limit is not None:
            _validate_positive_id(limit, "limit")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"offset must be a non-negative integer, got {offset!r}")

        with self._db.session_scope() as session:
            stmt = select(MeetingORM).order_by(MeetingORM.data.desc(), MeetingORM.id.desc())
            if include_segments:
                stmt = stmt.options(selectinload(MeetingORM.segments))
            if include_voices:
                stmt = stmt.options(selectinload(MeetingORM.voices))
            if offset:
                stmt = stmt.offset(offset)
            if limit is not None:
                stmt = stmt.limit(limit)

            rows = session.scalars(stmt).all()
            if not rows:
                return []

            counts_by_meeting: dict[int, int] = {}
            if not include_segments:
                meeting_ids = [row.id for row in rows]
                count_rows = session.execute(
                    select(SegmentORM.meeting_id, func.count(SegmentORM.id))
                    .where(SegmentORM.meeting_id.in_(meeting_ids))
                    .group_by(SegmentORM.meeting_id)
                ).all()
                counts_by_meeting = {int(mid): int(cnt) for mid, cnt in count_rows}

            return [
                _meeting_to_record(
                    row,
                    include_segments=include_segments,
                    include_voices=include_voices,
                    segment_count=counts_by_meeting.get(row.id, 0)
                    if not include_segments
                    else None,
                )
                for row in rows
            ]
