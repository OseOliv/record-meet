"""PostgreSQL engine lifecycle, session scoping and programmatic Alembic migrations."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alembic import command
from alembic.config import Config as AlembicConfig
from pydantic import SecretStr
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from storage.models import (
    DatabaseConfig,
    DatabaseConnectionError,
    MigrationError,
    StorageError,
    sanitize_error_message,
)

if TYPE_CHECKING:
    from config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS_DIR = PROJECT_ROOT / "migrations"
ALEMBIC_INI_PATH = PROJECT_ROOT / "alembic.ini"


def _coerce_database_config(
    database_url_or_config: str | SecretStr | DatabaseConfig,
) -> DatabaseConfig:
    if isinstance(database_url_or_config, DatabaseConfig):
        return database_url_or_config
    return DatabaseConfig(database_url=database_url_or_config)


def run_migrations(
    database_url_or_config: str | SecretStr | DatabaseConfig,
    *,
    revision: str = "head",
    downgrade: bool = False,
) -> None:
    """Run Alembic migrations programmatically without writing credentials to disk."""
    config = _coerce_database_config(database_url_or_config)
    if not MIGRATIONS_DIR.is_dir():
        raise MigrationError(f"Alembic migrations directory not found at '{MIGRATIONS_DIR}'.")

    ini_path = str(ALEMBIC_INI_PATH) if ALEMBIC_INI_PATH.is_file() else None
    alembic_cfg = AlembicConfig(ini_path)
    alembic_cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    alembic_cfg.attributes["database_url"] = config.database_url
    alembic_cfg.attributes["connect_timeout_s"] = config.connect_timeout_s
    alembic_cfg.attributes["skip_logging_config"] = True

    try:
        if downgrade:
            command.downgrade(alembic_cfg, revision)
        else:
            command.upgrade(alembic_cfg, revision)
    except StorageError:
        raise
    except (OperationalError, InterfaceError) as exc:
        detail = sanitize_error_message(str(exc), config.database_url)
        raise DatabaseConnectionError(
            f"Could not connect to PostgreSQL ({config.safe_url}) while running migrations: "
            f"{detail}"
        ) from None
    except Exception as exc:
        detail = sanitize_error_message(str(exc), config.database_url)
        raise MigrationError(
            f"Failed to run Alembic migrations on {config.safe_url}: {detail}"
        ) from None


def _safe_rollback(session: Session) -> None:
    try:
        session.rollback()
    except Exception:
        pass


class DatabaseManager:
    """Manages SQLAlchemy engine, connection pooling and transactional sessions."""

    def __init__(self, config: DatabaseConfig) -> None:
        if not isinstance(config, DatabaseConfig):
            raise TypeError(f"config must be a DatabaseConfig, got {type(config).__name__}")
        self._config = config
        self._lock = threading.Lock()
        self._engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> DatabaseManager:
        """Create a ``DatabaseManager`` from application ``Settings``."""
        return cls(DatabaseConfig.from_settings(settings, **overrides))

    @classmethod
    def from_url(cls, database_url: str | SecretStr, **overrides: Any) -> DatabaseManager:
        """Create a ``DatabaseManager`` directly from a PostgreSQL connection URL."""
        return cls(DatabaseConfig(database_url=database_url, **overrides))

    @property
    def config(self) -> DatabaseConfig:
        """Return the validated ``DatabaseConfig``."""
        return self._config

    @property
    def safe_url(self) -> str:
        """Return the normalized database URL with credentials redacted."""
        return self._config.safe_url

    def _ensure_initialized(self) -> tuple[Engine, sessionmaker[Session]]:
        with self._lock:
            if self._engine is None or self._session_factory is None:
                try:
                    engine = create_engine(
                        self._config.normalized_url(),
                        pool_size=self._config.pool_size,
                        max_overflow=self._config.max_overflow,
                        pool_pre_ping=self._config.pool_pre_ping,
                        echo=self._config.echo,
                        connect_args={"connect_timeout": self._config.connect_timeout_s},
                    )
                    session_factory = sessionmaker(
                        bind=engine,
                        expire_on_commit=False,
                        class_=Session,
                    )
                except Exception as exc:
                    detail = sanitize_error_message(str(exc), self._config.database_url)
                    raise DatabaseConnectionError(
                        f"Failed to initialize PostgreSQL engine for {self.safe_url}: {detail}"
                    ) from None
                self._engine = engine
                self._session_factory = session_factory
            return self._engine, self._session_factory

    @property
    def engine(self) -> Engine:
        """Return the lazily initialized SQLAlchemy ``Engine``."""
        return self._ensure_initialized()[0]

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy ``Session`` that commits or rolls back safely."""
        _, session_factory = self._ensure_initialized()
        session = session_factory()
        try:
            yield session
            session.commit()
        except StorageError:
            _safe_rollback(session)
            raise
        except (OperationalError, InterfaceError) as exc:
            _safe_rollback(session)
            detail = sanitize_error_message(str(exc), self._config.database_url)
            raise DatabaseConnectionError(
                f"PostgreSQL connection error ({self.safe_url}): {detail}"
            ) from None
        except DBAPIError as exc:
            _safe_rollback(session)
            if exc.connection_invalidated:
                detail = sanitize_error_message(str(exc), self._config.database_url)
                raise DatabaseConnectionError(
                    f"PostgreSQL connection lost ({self.safe_url}): {detail}"
                ) from None
            detail = sanitize_error_message(str(exc), self._config.database_url)
            raise StorageError(f"PostgreSQL query error ({self.safe_url}): {detail}") from None
        except SQLAlchemyError as exc:
            _safe_rollback(session)
            detail = sanitize_error_message(str(exc), self._config.database_url)
            raise StorageError(f"PostgreSQL storage error ({self.safe_url}): {detail}") from None
        except Exception:
            _safe_rollback(session)
            raise
        finally:
            session.close()

    def check_connection(self) -> bool:
        """Verify PostgreSQL connectivity by executing ``SELECT 1``."""
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except StorageError:
            raise
        except Exception as exc:
            detail = sanitize_error_message(str(exc), self._config.database_url)
            raise DatabaseConnectionError(
                f"Unable to connect to PostgreSQL ({self.safe_url}): {detail}"
            ) from None

    def run_migrations(self, revision: str = "head") -> None:
        """Run Alembic migrations against this manager's configured database."""
        run_migrations(self._config, revision=revision)

    def dispose(self) -> None:
        """Close pooled database connections and release the engine."""
        with self._lock:
            engine = self._engine
            self._engine = None
            self._session_factory = None
        if engine is not None:
            engine.dispose()

    def __enter__(self) -> DatabaseManager:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.dispose()

    def __repr__(self) -> str:
        return f"DatabaseManager(safe_url={self.safe_url!r})"

    def __str__(self) -> str:
        return self.__repr__()
