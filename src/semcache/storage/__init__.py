"""Postgres telemetry store: schema, engine and repositories.

Nothing in this package is on the critical path of answering a question. The gateway
must keep serving when Postgres is down; it just stops being able to explain itself.
"""

from __future__ import annotations

from semcache.storage.db import Database
from semcache.storage.models import (
    Base,
    DailySpendRow,
    RequestRecordRow,
    TenantRow,
    record_to_row,
)
from semcache.storage.repositories import (
    DEFAULT_BUCKET,
    MAX_ROW_LIMIT,
    PostgresBudgetTracker,
    PostgresStatsRepository,
    RequestRepository,
    TenantRepository,
)

__all__ = [
    "DEFAULT_BUCKET",
    "MAX_ROW_LIMIT",
    "Base",
    "DailySpendRow",
    "Database",
    "PostgresBudgetTracker",
    "PostgresStatsRepository",
    "RequestRecordRow",
    "RequestRepository",
    "TenantRepository",
    "TenantRow",
    "record_to_row",
]
