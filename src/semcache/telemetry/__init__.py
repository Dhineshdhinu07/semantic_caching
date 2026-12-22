"""Telemetry: what a request cost, how long it took, and where the answer came from.

Contracts live in :mod:`semcache.telemetry.base`; this package implements them.
"""

from __future__ import annotations

from semcache.telemetry.base import (
    CostCalculator,
    RequestRecord,
    StatsRepository,
    TelemetrySink,
)
from semcache.telemetry.cost import TariffCostCalculator
from semcache.telemetry.metrics import Metrics, get_metrics, reset_metrics
from semcache.telemetry.sink import BatchingTelemetrySink, NullSink, RecordWriter

__all__ = [
    "BatchingTelemetrySink",
    "CostCalculator",
    "Metrics",
    "NullSink",
    "RecordWriter",
    "RequestRecord",
    "StatsRepository",
    "TariffCostCalculator",
    "TelemetrySink",
    "get_metrics",
    "reset_metrics",
]
