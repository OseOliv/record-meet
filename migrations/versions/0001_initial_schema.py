"""Initial PostgreSQL schema for meetings, segments and voices.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-17 00:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "meetings",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column(
            "data",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("titulo", sa.Text(), nullable=False),
        sa.Column("wav_path", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "segments",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("meeting_id", sa.BigInteger(), nullable=False),
        sa.Column("t_ini", sa.Double(), nullable=False),
        sa.Column("t_fim", sa.Double(), nullable=True),
        sa.Column("voice_id", sa.Text(), nullable=True),
        sa.Column("t_falante", sa.Text(), nullable=False),
        sa.Column("texto", sa.Text(), nullable=False),
        sa.CheckConstraint("t_ini >= 0", name="ck_segments_t_ini_non_negative"),
        sa.CheckConstraint(
            "t_fim IS NULL OR t_fim >= t_ini",
            name="ck_segments_t_fim_gte_t_ini",
        ),
        sa.ForeignKeyConstraint(["meeting_id"], ["meetings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_segments_meeting_id_t_ini", "segments", ["meeting_id", "t_ini"])
    op.create_index("ix_segments_meeting_id_voice_id", "segments", ["meeting_id", "voice_id"])

    op.create_table(
        "voices",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("meeting_id", sa.BigInteger(), nullable=False),
        sa.Column("voice_id", sa.Text(), nullable=False),
        sa.Column("display_name", sa.Text(), nullable=True),
        sa.Column("centroid", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("sample_count", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("total_speech_s", sa.Double(), server_default=sa.text("0.0"), nullable=False),
        sa.ForeignKeyConstraint(["meeting_id"], ["meetings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("meeting_id", "voice_id", name="uq_voices_meeting_id_voice_id"),
    )


def downgrade() -> None:
    op.drop_table("voices")
    op.drop_index("ix_segments_meeting_id_voice_id", table_name="segments")
    op.drop_index("ix_segments_meeting_id_t_ini", table_name="segments")
    op.drop_table("segments")
    op.drop_table("meetings")
