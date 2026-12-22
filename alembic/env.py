"""Alembic environment.

Two decisions worth knowing about:

* The DSN comes from :class:`semcache.config.Settings`, not from ``alembic.ini``. One
  source of truth means ``alembic upgrade head`` in a container cannot accidentally
  migrate a different database than the gateway in the next container is using.
* The engine is async, because the application's DSN is an asyncpg one. Running
  migrations through a second, sync driver would mean keeping a second dependency and
  a second set of connection semantics correct.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig
from typing import Any

from alembic import context
from sqlalchemy import Connection, pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from semcache.config import Settings
from semcache.storage.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Autogenerate compares the live schema against this.
target_metadata = Base.metadata


def _database_url() -> str:
    """Resolve the DSN, most explicit first.

    1. ``-x dsn=...`` on the command line.
    2. ``sqlalchemy.url``, when something set it. Alembic's own knob has to work:
       driving alembic from a test with a programmatic ``Config`` is the normal way
       to do it, and silently ignoring the url it sets points the migration at the
       development database instead.
    3. :class:`Settings`, which reads the environment. The usual path.
    """
    override = context.get_x_argument(as_dictionary=True).get("dsn")
    if override:
        return str(override)
    configured = (config.get_main_option("sqlalchemy.url") or "").strip()
    if configured:
        return configured
    return Settings().postgres.dsn


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it.

    Used to hand a reviewable script to a DBA, which is how schema changes reach
    production in environments where the app has no DDL rights.
    """
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # Without these, autogenerate silently misses a widened NUMERIC or a changed
        # default -- exactly the edits that corrupt cost data rather than crash.
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    section: dict[str, Any] = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = _database_url()

    connectable = async_engine_from_config(
        section,
        prefix="sqlalchemy.",
        # NullPool: a migration run is a short-lived process. Pooling would only keep
        # connections open past the DDL and delay the container exiting.
        poolclass=pool.NullPool,
    )
    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
