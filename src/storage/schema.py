"""SQLAlchemy 2.x ORM schema definitions for PostgreSQL persistence."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for Record Meet PostgreSQL ORM models."""


class MeetingORM(Base):
    """Persisted meeting metadata."""

    __tablename__ = "meetings"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    data: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    titulo: Mapped[str] = mapped_column(Text, nullable=False)
    wav_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    segments: Mapped[list[SegmentORM]] = relationship(
        back_populates="meeting",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="SegmentORM.t_ini, SegmentORM.id",
    )
    voices: Mapped[list[VoiceORM]] = relationship(
        back_populates="meeting",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="VoiceORM.id",
    )


class SegmentORM(Base):
    """Persisted transcript segment linked to a meeting."""

    __tablename__ = "segments"
    __table_args__ = (
        Index("ix_segments_meeting_id_t_ini", "meeting_id", "t_ini"),
        Index("ix_segments_meeting_id_voice_id", "meeting_id", "voice_id"),
        CheckConstraint("t_ini >= 0", name="ck_segments_t_ini_non_negative"),
        CheckConstraint("t_fim IS NULL OR t_fim >= t_ini", name="ck_segments_t_fim_gte_t_ini"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    meeting_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("meetings.id", ondelete="CASCADE"),
        nullable=False,
    )
    t_ini: Mapped[float] = mapped_column(Double, nullable=False)
    t_fim: Mapped[float | None] = mapped_column(Double, nullable=True)
    voice_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    t_falante: Mapped[str] = mapped_column(Text, nullable=False)
    texto: Mapped[str] = mapped_column(Text, nullable=False)

    meeting: Mapped[MeetingORM] = relationship(back_populates="segments")


class VoiceORM(Base):
    """Persisted speaker voice profile and enrolled display name per meeting."""

    __tablename__ = "voices"
    __table_args__ = (
        UniqueConstraint("meeting_id", "voice_id", name="uq_voices_meeting_id_voice_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    meeting_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("meetings.id", ondelete="CASCADE"),
        nullable=False,
    )
    voice_id: Mapped[str] = mapped_column(Text, nullable=False)
    display_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    centroid: Mapped[list[float] | None] = mapped_column(JSONB, nullable=True)
    sample_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default=text("1"),
    )
    total_speech_s: Mapped[float] = mapped_column(
        Double,
        nullable=False,
        server_default=text("0.0"),
    )

    meeting: Mapped[MeetingORM] = relationship(back_populates="voices")
