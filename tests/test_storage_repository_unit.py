"""Unit tests for DatabaseManager error handling and MeetingRepository input validation."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy.exc import OperationalError

import storage.database as database_module
from storage.database import DatabaseManager, run_migrations
from storage.models import DatabaseConnectionError
from storage.repository import MeetingRepository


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
