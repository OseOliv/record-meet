"""Alembic migration environment for Record Meet PostgreSQL storage."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from config import Settings
from storage.models import StorageConfigurationError, normalize_database_url
from storage.schema import Base

config = context.config

if config.config_file_name is not None and not config.attributes.get("skip_logging_config"):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_database_url() -> str:
    raw_url = config.attributes.get("database_url")
    if raw_url:
        return normalize_database_url(raw_url)

    configured_url = config.get_main_option("sqlalchemy.url")
    if configured_url:
        return normalize_database_url(configured_url)

    settings = Settings()
    if settings.database_url is None or not settings.has_database_url:
        raise StorageConfigurationError(
            "DATABASE_URL is not configured. Set DATABASE_URL in .env "
            "(see .env.example) before running Alembic migrations."
        )
    return normalize_database_url(settings.database_url)


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode using a normalized PostgreSQL URL."""
    url = _resolve_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode against PostgreSQL."""
    provided_connection = config.attributes.get("connection")
    if provided_connection is not None:
        context.configure(
            connection=provided_connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    url = _resolve_database_url()
    connect_args: dict[str, object] = {}
    connect_timeout = config.attributes.get("connect_timeout_s")
    if isinstance(connect_timeout, int) and connect_timeout > 0:
        connect_args["connect_timeout"] = connect_timeout

    connectable = create_engine(
        url,
        poolclass=pool.NullPool,
        connect_args=connect_args,
    )

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
            )

            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
