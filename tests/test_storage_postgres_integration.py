"""Real PostgreSQL integration tests (executed when TEST_DATABASE_URL is set)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import text

from config import Settings
from diarization.models import DiarizedSegment, VoiceProfile
from preflight import probe_database_connection
from storage.database import DatabaseManager, run_migrations
from storage.exporter import write_transcript_export
from storage.models import DatabaseConnectionError, MeetingNotFoundError
from storage.repository import MeetingRepository

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="Set TEST_DATABASE_URL to run PostgreSQL integration tests.",
)


@pytest.fixture()
def migrated_db() -> Iterator[DatabaseManager]:
    run_migrations(TEST_DATABASE_URL, revision="head")
    manager = DatabaseManager.from_url(TEST_DATABASE_URL, connect_timeout_s=5)
    try:
        with manager.session_scope() as session:
            session.execute(
                text("TRUNCATE TABLE voices, segments, meetings RESTART IDENTITY CASCADE")
            )
        yield manager
    finally:
        manager.dispose()


def test_alembic_migrations_schema_indexes_cascade_and_downgrade() -> None:
    run_migrations(TEST_DATABASE_URL, revision="base", downgrade=True)
    run_migrations(TEST_DATABASE_URL, revision="head")

    with DatabaseManager.from_url(TEST_DATABASE_URL) as db:
        assert db.check_connection() is True

        with db.session_scope() as session:
            tables = set(
                session.scalars(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'public'"
                    )
                ).all()
            )
            assert {"meetings", "segments", "voices"}.issubset(tables)

            indexes = set(
                session.scalars(
                    text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
                ).all()
            )
            assert "ix_segments_meeting_id_t_ini" in indexes
            assert "ix_segments_meeting_id_voice_id" in indexes

            delete_rules = set(
                session.scalars(
                    text(
                        "SELECT rc.delete_rule "
                        "FROM information_schema.referential_constraints rc "
                        "JOIN information_schema.table_constraints tc "
                        "  ON rc.constraint_name = tc.constraint_name "
                        "WHERE tc.table_schema = 'public' "
                        "  AND tc.table_name IN ('segments', 'voices')"
                    )
                ).all()
            )
            assert delete_rules == {"CASCADE"}

    run_migrations(TEST_DATABASE_URL, revision="base", downgrade=True)
    with DatabaseManager.from_url(TEST_DATABASE_URL) as db:
        with db.session_scope() as session:
            remaining = set(
                session.scalars(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'public'"
                    )
                ).all()
            )
            assert "meetings" not in remaining
            assert "segments" not in remaining
            assert "voices" not in remaining

    run_migrations(TEST_DATABASE_URL, revision="head")


def test_meeting_crud_and_incremental_segment_durability(migrated_db: DatabaseManager) -> None:
    repo = MeetingRepository(migrated_db)

    default_meeting = repo.create_meeting()
    assert default_meeting.titulo.startswith("Reunião ")
    assert default_meeting.data.tzinfo is not None

    updated = repo.update_meeting_title(default_meeting.id, "Alinhamento Técnico")
    assert updated.titulo == "Alinhamento Técnico"

    updated_wav = repo.update_meeting_wav_path(default_meeting.id, "data/alinhamento.wav")
    assert updated_wav.wav_path == "data/alinhamento.wav"

    seg1 = repo.add_segment(
        default_meeting.id,
        t_ini=15.0,
        t_fim=19.5,
        t_falante="Voz 1",
        voice_id="Voz 1",
        texto="Segundo segmento fora de ordem na inserção.",
    )
    seg2 = repo.add_segment(
        default_meeting.id,
        t_ini=3.0,
        t_fim=7.2,
        t_falante="Voz 2",
        voice_id="Voz 2",
        texto="Primeiro segmento cronológico.",
    )
    assert seg1.id != seg2.id

    # Verify durability through an independent DatabaseManager/connection.
    with DatabaseManager.from_url(TEST_DATABASE_URL) as separate_db:
        separate_repo = MeetingRepository(separate_db)
        loaded = separate_repo.get_meeting(default_meeting.id, include_segments=True)
        assert loaded is not None
        assert loaded.titulo == "Alinhamento Técnico"
        assert loaded.wav_path == "data/alinhamento.wav"
        assert [s.t_ini for s in loaded.segments] == [3.0, 15.0]
        assert loaded.segment_count == 2

    with pytest.raises(MeetingNotFoundError):
        repo.update_meeting_title(999999, "Inexistente")
    with pytest.raises(MeetingNotFoundError):
        repo.add_segment(999999, t_ini=0.0, t_falante="Voz 1", texto="x")


def test_diarized_segment_upsert_voice_and_rename_voice_flows(
    migrated_db: DatabaseManager,
) -> None:
    repo = MeetingRepository(migrated_db)
    meeting = repo.create_meeting(titulo="Sprint Review")

    diarized = DiarizedSegment(
        sequence=0,
        t_ini=5.0,
        t_fim=9.0,
        text="Vamos revisar as entregas da sprint.",
        voice_id="Voz 1",
        speaker_name="Voz 1",
    )
    repo.add_diarized_segment(meeting.id, diarized)
    # Segment without voice_id (legacy/fallback match via t_falante == voice_id)
    repo.add_segment(
        meeting.id,
        t_ini=12.0,
        t_falante="Voz 1",
        voice_id=None,
        texto="Confirmando o prazo para sexta-feira.",
    )
    repo.add_segment(
        meeting.id,
        t_ini=20.0,
        t_falante="Voz 2",
        voice_id="Voz 2",
        texto="Perfeito, combinado!",
    )

    profile = VoiceProfile(
        voice_id="Voz 1",
        centroid=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        display_name=None,
        sample_count=2,
        total_speech_s=8.5,
    )
    saved_voice = repo.upsert_voice(meeting.id, profile)
    assert saved_voice.voice_id == "Voz 1"
    assert saved_voice.sample_count == 2
    assert saved_voice.to_voice_profile().voice_id == "Voz 1"

    updated_count = repo.rename_voice(meeting.id, "Voz 1", "Carla")
    assert updated_count == 2

    # Upserting updated embedding without display_name must preserve enrolled name.
    updated_profile = VoiceProfile(
        voice_id="Voz 1",
        centroid=np.array([0.8, 0.6, 0.0], dtype=np.float32),
        display_name=None,
        sample_count=4,
        total_speech_s=15.0,
    )
    preserved = repo.upsert_voice(meeting.id, updated_profile)
    assert preserved.display_name == "Carla"
    assert preserved.sample_count == 4

    # Second rename must still update both segments (including the fallback one now linked).
    second_count = repo.rename_voice(meeting.id, "Voz 1", "Carla Mendes")
    assert second_count == 2

    segments = repo.get_segments(meeting.id)
    assert [(s.t_falante, s.voice_id) for s in segments] == [
        ("Carla Mendes", "Voz 1"),
        ("Carla Mendes", "Voz 1"),
        ("Voz 2", "Voz 2"),
    ]

    voices = repo.list_voices(meeting.id)
    by_id = {v.voice_id: v for v in voices}
    assert by_id["Voz 1"].display_name == "Carla Mendes"

    # Renaming Voz 2 to " carla mendes " merges into Voz 1 atomically
    merge_res = repo.rename_or_merge_voice(meeting.id, "Voz 2", "  carla mendes  ")
    assert merge_res.merged is True
    assert merge_res.merged_from_voice_id == "Voz 2"
    assert merge_res.merged_into_voice_id == "Voz 1"
    assert merge_res.voice.voice_id == "Voz 1"
    assert merge_res.voice.display_name == "Carla Mendes"
    assert [v.voice_id for v in repo.list_voices(meeting.id)] == ["Voz 1"]
    assert all(
        s.voice_id == "Voz 1" and s.t_falante == "Carla Mendes"
        for s in repo.get_segments(meeting.id)
    )


def test_list_meetings_ordering_delete_cascade_and_end_to_end_export(
    migrated_db: DatabaseManager,
    tmp_path: Path,
) -> None:
    repo = MeetingRepository(migrated_db)
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)

    older = repo.create_meeting(titulo="Reunião Antiga", data=t0)
    newer = repo.create_meeting(
        titulo="Reunião de Arquitetura — São Paulo",
        data=t0 + timedelta(hours=2),
        wav_path="data/arq.wav",
    )

    repo.add_segment(older.id, t_ini=1.0, t_falante="Voz 1", voice_id="Voz 1", texto="Oi")
    repo.add_segment(
        newer.id,
        t_ini=65.0,
        t_falante="José",
        voice_id="Voz 1",
        texto="A migração em PostgreSQL está pronta.",
    )
    repo.add_segment(
        newer.id,
        t_ini=10.0,
        t_falante="Ana",
        voice_id="Voz 2",
        texto="Bom dia, pessoal! Vamos começar.",
    )

    listed = repo.list_meetings(include_segments=True)
    assert [m.id for m in listed] == [newer.id, older.id]
    assert [s.t_ini for s in listed[0].segments] == [10.0, 65.0]

    listed_no_segments = repo.list_meetings(include_segments=False)
    assert [(m.id, m.segment_count) for m in listed_no_segments] == [(newer.id, 2), (older.id, 1)]

    txt_path = write_transcript_export(listed[0], "txt", tmp_path / "out.txt")
    md_path = write_transcript_export(listed[0], "md", tmp_path / "out.md")
    assert txt_path.read_text(encoding="utf-8") == (
        "[00:10] Ana: Bom dia, pessoal! Vamos começar.\n"
        "[01:05] José: A migração em PostgreSQL está pronta.\n"
    )
    md_text = md_path.read_text(encoding="utf-8")
    assert "# Reunião de Arquitetura — São Paulo" in md_text
    assert "[00:10] **Ana**: Bom dia, pessoal! Vamos começar." in md_text

    assert repo.delete_meeting(newer.id) is True
    assert repo.delete_meeting(newer.id) is False
    assert repo.get_meeting(newer.id) is None

    with migrated_db.session_scope() as session:
        orphan_segments = session.scalar(
            text("SELECT COUNT(*) FROM segments WHERE meeting_id = :mid"),
            {"mid": newer.id},
        )
        orphan_voices = session.scalar(
            text("SELECT COUNT(*) FROM voices WHERE meeting_id = :mid"),
            {"mid": newer.id},
        )
        assert orphan_segments == 0
        assert orphan_voices == 0


def test_probe_database_connection_and_unavailable_port_error_sanitization(
    migrated_db: DatabaseManager,
) -> None:
    _ = migrated_db
    ok_settings = Settings(_env_file=None, database_url=TEST_DATABASE_URL)
    ok_result = probe_database_connection(ok_settings)
    assert ok_result.reachable is True
    assert ok_result.error is None

    secret = "SecretShouldNeverLeak88"
    bad_url = f"postgresql://record_meet:{secret}@127.0.0.1:1/record_meet"
    bad_settings = Settings(_env_file=None, database_url=bad_url)
    bad_result = probe_database_connection(bad_settings)
    assert bad_result.reachable is False
    assert bad_result.error is not None
    assert secret not in bad_result.error
    assert bad_result.safe_url is not None
    assert secret not in bad_result.safe_url

    with DatabaseManager.from_url(bad_url, connect_timeout_s=1) as bad_db:
        with pytest.raises(DatabaseConnectionError) as exc_info:
            bad_db.check_connection()
        assert secret not in str(exc_info.value)
        assert exc_info.value.__cause__ is None
