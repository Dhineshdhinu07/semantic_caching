"""Async engine, session factory and health probe for the telemetry store.

Postgres is a *degradable* dependency here: losing it costs the dashboard its data,
it must never cost a user their answer. That shapes every default in this module —
short pool timeouts, a server-side statement timeout, and a ``health()`` that reports
failure rather than raising it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from semcache.config import PostgresSettings
from semcache.errors import ConfigError
from semcache.logging import get_logger

_log = get_logger(__name__)

# Recycle below the one-hour mark most managed Postgres proxies (pgbouncer, RDS Proxy)
# use to reap idle server connections, so we never hand out a socket they just closed.
_POOL_RECYCLE_S = 1_800

_APPLICATION_NAME = "semcache-gateway"


def _connect_args(settings: PostgresSettings) -> dict[str, Any]:
    """Driver-specific connection options, including the per-connection statement timeout.

    The timeout is set on the *connection*, not per query, so it applies to every
    statement the pool ever runs, including ones added later by someone who forgets.
    asyncpg takes it through ``server_settings``; the libpq-based drivers take the
    same thing as a startup ``options`` string.
    """
    timeout_ms = settings.statement_timeout_ms
    if "asyncpg" in settings.dsn:
        return {
            "server_settings": {
                "statement_timeout": str(timeout_ms),
                "application_name": _APPLICATION_NAME,
                # Force UTC so a server with a local timezone cannot hand back
                # datetimes that silently shift every dashboard bucket.
                "timezone": "UTC",
            },
            # Server-side prepared statements break through transaction-pooling
            # proxies; asyncpg's own cache is enough and is per-connection.
            "statement_cache_size": 0,
        }
    return {"options": f"-c statement_timeout={timeout_ms} -c timezone=UTC"}


class Database:
    """Owns the async engine and session factory for one process.

    Construct once at startup, ``await init()``, and hand the instance to repositories.
    """

    def __init__(self, settings: PostgresSettings) -> None:
        self._settings = settings
        self._engine: AsyncEngine | None = None
        self._sessionmaker: async_sessionmaker[AsyncSession] | None = None

    # ------------------------------------------------------------------ lifecycle
    async def init(self) -> None:
        """Create the engine and session factory. Idempotent.

        Does not connect: SQLAlchemy pools lazily, so a Postgres that is still booting
        does not block our startup. Call :meth:`health` if you need to know.
        """
        if self._engine is not None:
            return

        self._engine = create_async_engine(
            self._settings.dsn,
            echo=self._settings.echo,
            pool_size=self._settings.pool_size,
            max_overflow=self._settings.max_overflow,
            pool_timeout=self._settings.pool_timeout_s,
            pool_recycle=_POOL_RECYCLE_S,
            # A dead connection handed to the telemetry sink would be swallowed as a
            # write failure and the records lost; one round-trip per checkout is a
            # cheaper price than silently dropping the dashboard's data.
            pool_pre_ping=True,
            connect_args=_connect_args(self._settings),
        )
        self._sessionmaker = async_sessionmaker(
            self._engine,
            expire_on_commit=False,
            autoflush=False,
        )
        _log.info(
            "database.init",
            pool_size=self._settings.pool_size,
            max_overflow=self._settings.max_overflow,
            statement_timeout_ms=self._settings.statement_timeout_ms,
            enabled=self._settings.enabled,
        )

    async def aclose(self) -> None:
        """Dispose the pool. Safe to call twice and safe to call before :meth:`init`."""
        if self._engine is None:
            return
        engine, self._engine = self._engine, None
        self._sessionmaker = None
        try:
            await engine.dispose()
        except SQLAlchemyError as exc:  # pragma: no cover - dispose rarely fails
            _log.warning("database.dispose_failed", error=str(exc))
        else:
            _log.info("database.closed")

    # ---------------------------------------------------------------------- access
    @property
    def settings(self) -> PostgresSettings:
        return self._settings

    @property
    def is_enabled(self) -> bool:
        """Whether config says this process should be using Postgres at all."""
        return self._settings.enabled

    @property
    def is_initialized(self) -> bool:
        return self._engine is not None

    @property
    def engine(self) -> AsyncEngine:
        """The live engine. Raises :class:`ConfigError` if :meth:`init` has not run."""
        if self._engine is None:
            raise ConfigError("database engine is not initialised; call init() first")
        return self._engine

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Unit of work: commits on clean exit, rolls back on any exception.

        ``BaseException`` and not ``Exception`` because a cancelled request must also
        roll back — otherwise a shutdown mid-transaction leaves a connection returned
        to the pool with an open transaction on it.
        """
        if self._sessionmaker is None:
            raise ConfigError("database is not initialised; call init() first")
        async with self._sessionmaker() as session:
            try:
                yield session
                await session.commit()
            except BaseException:
                await session.rollback()
                raise

    # ---------------------------------------------------------------------- health
    async def health(self) -> bool:
        """``True`` if a trivial query round-trips. Never raises.

        Used by ``/readyz``. A probe that raises turns a degraded dependency into a
        crash-looping pod, which is strictly worse than reporting ``False``.
        """
        if self._engine is None:
            return False
        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except (SQLAlchemyError, OSError) as exc:
            _log.warning("database.health_failed", error=str(exc), error_type=type(exc).__name__)
            return False
        return True
