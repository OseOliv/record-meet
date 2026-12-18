"""Unit tests for DatabaseManager error handling and MeetingRepository input validation."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from sqlalchemy import BigInteger, create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

import storage.database as database_module
from storage.database import DatabaseManager, run_migrations
from storage.models import DatabaseConnectionError
from storage.repository import MeetingRepository, _combine_centroids
from storage.schema import Base, MeetingORM, SegmentORM, VoiceORM


def _unreachable_url(password: str = "MyUltraSecretPass42") -> str:
    # Port 1 on loopback refuses connections immediately without hanging.
    return f"postgresql://record_meet:{password}@127.0.0.1:1/record_meet"


def test_database_manager_repr_and_check_connection_never_leak_password() -> None:
    secret = "MyUltraSecretPass42"
    manager = DatabaseManager.from_url(_unreachable_url(secret), connect_timeout_s=1)
    try:
        assert secret not in repr(manager)
        assert secret not in str(manager)

        with pytest.raises(DatabaseConnectionError) as exc_info:
            manager.check_connection()

        assert secret not in str(exc_info.value)
        assert secret not in repr(exc_info.value)
        assert exc_info.value.__cause__ is None
    finally:
        manager.dispose()


def test_run_migrations_unreachable_db_raises_sanitized_connection_error() -> None:
    secret = "MigrationSecretPass77"
    with pytest.raises(DatabaseConnectionError) as exc_info:
        run_migrations(_unreachable_url(secret))

    assert secret not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_repository_validates_inputs_before_hitting_database() -> None:
    manager = DatabaseManager.from_url(_unreachable_url(), connect_timeout_s=1)
    repo = MeetingRepository(manager)
    try:
        with pytest.raises(ValueError, match="meeting_id"):
            repo.get_meeting(0)

        with pytest.raises(ValueError, match="titulo"):
            repo.update_meeting_title(1, "   ")

        with pytest.raises(ValueError, match="t_ini"):
            repo.add_segment(1, t_ini=-0.5, t_falante="Voz 1", texto="oi")

        with pytest.raises(ValueError, match="t_ini"):
            repo.add_segment(1, t_ini=float("nan"), t_falante="Voz 1", texto="oi")

        with pytest.raises(ValueError, match="t_fim"):
            repo.add_segment(1, t_ini=10.0, t_fim=9.0, t_falante="Voz 1", texto="oi")

        with pytest.raises(ValueError, match="t_falante"):
            repo.add_segment(1, t_ini=1.0, t_falante="   ", texto="oi")

        with pytest.raises(ValueError, match="new_name"):
            repo.rename_voice(1, "Voz 1", "   ")

        with pytest.raises(ValueError, match="limit"):
            repo.list_meetings(limit=0)

        with pytest.raises(ValueError, match="offset"):
            repo.list_meetings(offset=-1)
    finally:
        manager.dispose()


def test_database_manager_concurrent_lazy_init_creates_single_engine_and_disposes_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_engines: list[object] = []
    disposed_engines: list[object] = []

    class _FakeEngine:
        def dispose(self) -> None:
            disposed_engines.append(self)

    class _FakeSession:
        def commit(self) -> None:
            pass

        def rollback(self) -> None:
            pass

        def close(self) -> None:
            pass

    def fake_create_engine(*args: object, **kwargs: object) -> _FakeEngine:
        # Artificial delay widens the race window if locking were missing.
        time.sleep(0.02)
        eng = _FakeEngine()
        created_engines.append(eng)
        return eng

    def fake_sessionmaker(*args: object, **kwargs: object) -> object:
        return lambda: _FakeSession()

    monkeypatch.setattr(database_module, "create_engine", fake_create_engine)
    monkeypatch.setattr(database_module, "sessionmaker", fake_sessionmaker)

    manager = DatabaseManager.from_url(_unreachable_url())
    barrier = threading.Barrier(8)

    def worker(idx: int) -> object:
        barrier.wait()
        if idx % 2 == 0:
            return manager.engine
        with manager.session_scope():
            return manager.engine

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))

    assert len(created_engines) == 1
    assert all(eng is created_engines[0] for eng in results)

    manager.dispose()
    manager.dispose()
    assert disposed_engines == [created_engines[0]]


def test_session_scope_rollback_failure_still_raises_sanitized_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "RollbackSecret99"
    url = _unreachable_url(secret)

    class _FailingRollbackSession:
        def commit(self) -> None:
            raise OperationalError(
                "SELECT 1",
                {},
                RuntimeError(f"lost connection to {url} with password '{secret}'"),
            )

        def rollback(self) -> None:
            raise RuntimeError(f"secondary rollback failure exposing {secret}")

        def close(self) -> None:
            pass

    class _FakeEngine:
        def dispose(self) -> None:
            pass

    monkeypatch.setattr(database_module, "create_engine", lambda *a, **kw: _FakeEngine())
    monkeypatch.setattr(
        database_module,
        "sessionmaker",
        lambda *a, **kw: (lambda: _FailingRollbackSession()),
    )

    manager = DatabaseManager.from_url(url)
    try:
        with pytest.raises(DatabaseConnectionError) as exc_info:
            with manager.session_scope():
                pass

        assert secret not in str(exc_info.value)
        assert secret not in repr(exc_info.value)
        assert exc_info.value.__cause__ is None
    finally:
        manager.dispose()


def test_combine_centroids_handles_weighted_sum_and_missing_vectors() -> None:
    assert _combine_centroids(None, 1.0, None, 1.0) is None
    assert _combine_centroids([1.0, 0.0], 2.0, None, 1.0) == [1.0, 0.0]
    assert _combine_centroids(None, 2.0, [0.0, 1.0], 1.0) == [0.0, 1.0]

    combined = _combine_centroids([1.0, 0.0], 3.0, [0.0, 1.0], 4.0)
    assert combined is not None
    assert combined[0] == pytest.approx(0.6, abs=1e-5)
    assert combined[1] == pytest.approx(0.8, abs=1e-5)

    # Mismatched dimensions preserve target centroid safely
    assert _combine_centroids([1.0, 0.0], 2.0, [0.0, 1.0, 0.0], 2.0) == [1.0, 0.0]


@compiles(BigInteger, "sqlite")
def _compile_bigint_sqlite(_type: object, _compiler: object, **_kw: object) -> str:
    return "INTEGER"


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type: object, _compiler: object, **_kw: object) -> str:
    return "JSON"


class _SQLiteDbManager(DatabaseManager):
    """Minimal DatabaseManager stand-in backed by a real SQLAlchemy 2.x SQLite engine."""

    def __init__(self, engine: object, *, session_hook: object | None = None) -> None:
        self._engine = engine  # type: ignore[assignment]
        self._session_hook = session_hook

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = Session(self._engine)
        if callable(self._session_hook):
            self._session_hook(session)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def test_rename_or_merge_voice_sqlalchemy_identity_map_merge_and_populate_existing() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = _SQLiteDbManager(engine)
    repo = MeetingRepository(db)  # type: ignore[arg-type]

    try:
        with db.session_scope() as session:
            meeting = MeetingORM(titulo="Review SQLAlchemy")
            session.add(meeting)
            session.flush()
            meeting_id = meeting.id

            session.add_all(
                [
                    VoiceORM(
                        meeting_id=meeting_id,
                        voice_id="Voz 1",
                        display_name=None,
                        centroid=[1.0, 0.0],
                        sample_count=2,
                        total_speech_s=4.0,
                    ),
                    VoiceORM(
                        meeting_id=meeting_id,
                        voice_id="Voz 2",
                        display_name=None,
                        centroid=[0.0, 1.0],
                        sample_count=1,
                        total_speech_s=2.0,
                    ),
                    SegmentORM(
                        meeting_id=meeting_id,
                        t_ini=1.0,
                        t_fim=3.0,
                        voice_id="Voz 1",
                        t_falante="Voz 1",
                        texto="Olá",
                    ),
                    SegmentORM(
                        meeting_id=meeting_id,
                        t_ini=3.5,
                        t_fim=5.5,
                        voice_id="Voz 2",
                        t_falante="Voz 2",
                        texto="Tudo bem",
                    ),
                ]
            )

        # Simple rename: select(VoiceORM) loads source_row into the identity map with
        # display_name=None before the update; the returned record must carry "Ana".
        rename_res = repo.rename_or_merge_voice(meeting_id, "Voz 1", "Ana")
        assert rename_res.merged is False
        assert rename_res.previous_name == "Voz 1"
        assert rename_res.voice.voice_id == "Voz 1"
        assert rename_res.voice.display_name == "Ana"
        assert rename_res.voice.speaker_name == "Ana"
        assert rename_res.updated_segments == 1

        # Add a legacy target segment (voice_id IS NULL, t_falante == "Voz 1") before merge
        with db.session_scope() as session:
            session.add(
                SegmentORM(
                    meeting_id=meeting_id,
                    t_ini=6.0,
                    t_fim=7.0,
                    voice_id=None,
                    t_falante="Voz 1",
                    texto="Legado",
                )
            )

        # Merge Voz 2 into Voz 1 ("Ana") and backfill legacy target segment
        merge_res = repo.rename_or_merge_voice(meeting_id, "Voz 2", "  ana  ")
        assert merge_res.merged is True
        assert merge_res.merged_from_voice_id == "Voz 2"
        assert merge_res.merged_into_voice_id == "Voz 1"
        assert merge_res.voice.voice_id == "Voz 1"
        assert merge_res.voice.display_name == "Ana"
        assert merge_res.voice.sample_count == 3
        assert merge_res.voice.total_speech_s == pytest.approx(6.0)
        assert merge_res.updated_segments == 2

        with db.session_scope() as session:
            voices = list(
                session.scalars(
                    select(VoiceORM).where(VoiceORM.meeting_id == meeting_id)
                ).all()
            )
            assert [v.voice_id for v in voices] == ["Voz 1"]
            assert voices[0].display_name == "Ana"

            segments = list(
                session.scalars(
                    select(SegmentORM)
                    .where(SegmentORM.meeting_id == meeting_id)
                    .order_by(SegmentORM.t_ini)
                ).all()
            )
            assert len(segments) == 3
            assert all(seg.voice_id == "Voz 1" and seg.t_falante == "Ana" for seg in segments)

        # Branch where source_row is None must pass execution_options={"populate_existing": True}
        with db.session_scope() as session:
            session.add(
                SegmentORM(
                    meeting_id=meeting_id,
                    t_ini=8.0,
                    t_fim=9.0,
                    voice_id=None,
                    t_falante="Voz 9",
                    texto="Somente segmento legado",
                )
            )

        captured_upsert_options: list[dict[str, object] | None] = []

        def _hook(session: Session) -> None:
            orig_execute = session.execute

            def _wrapped_execute(
                statement: object,
                *args: object,
                **kwargs: object,
            ) -> object:
                if getattr(statement, "is_insert", False):
                    captured_upsert_options.append(kwargs.get("execution_options"))  # type: ignore[arg-type]
                    inserted = VoiceORM(
                        meeting_id=meeting_id,
                        voice_id="Voz 9",
                        display_name="Beatriz",
                        centroid=None,
                        sample_count=1,
                        total_speech_s=0.0,
                    )
                    session.add(inserted)
                    session.flush()

                    class _ScalarResult:
                        def scalar_one(self) -> VoiceORM:
                            return inserted

                    return _ScalarResult()
                return orig_execute(statement, *args, **kwargs)  # type: ignore[arg-type]

            session.execute = _wrapped_execute  # type: ignore[method-assign]

        hooked_repo = MeetingRepository(_SQLiteDbManager(engine, session_hook=_hook))  # type: ignore[arg-type]
        new_row_res = hooked_repo.rename_or_merge_voice(meeting_id, "Voz 9", "Beatriz")
        assert captured_upsert_options == [{"populate_existing": True}]
        assert new_row_res.merged is False
        assert new_row_res.voice.voice_id == "Voz 9"
        assert new_row_res.voice.display_name == "Beatriz"
        assert new_row_res.updated_segments == 1
    finally:
        engine.dispose()
